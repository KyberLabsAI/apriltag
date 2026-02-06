#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

extern "C" {
#include "apriltag.h"
#include "apriltag_pose.h"
#include "tag16h5.h"
#include "tag25h9.h"
#include "tag36h10.h"
#include "tag36h11.h"
#include "tagCircle21h7.h"
#include "tagCircle49h12.h"
#include "tagCustom48h12.h"
#include "tagStandard41h12.h"
#include "tagStandard52h13.h"
}

namespace nb = nanobind;

// ---------------------------------------------------------------------------
// Family dispatch table
// ---------------------------------------------------------------------------

using FamilyCreate = apriltag_family_t *(*)();
using FamilyDestroy = void (*)(apriltag_family_t *);

struct FamilyEntry {
    FamilyCreate create;
    FamilyDestroy destroy;
};

static const std::unordered_map<std::string, FamilyEntry> &family_table() {
    static const std::unordered_map<std::string, FamilyEntry> table = {
        {"tag16h5",         {tag16h5_create,         tag16h5_destroy}},
        {"tag25h9",         {tag25h9_create,         tag25h9_destroy}},
        {"tag36h10",        {tag36h10_create,         tag36h10_destroy}},
        {"tag36h11",        {tag36h11_create,         tag36h11_destroy}},
        {"tagCircle21h7",   {tagCircle21h7_create,   tagCircle21h7_destroy}},
        {"tagCircle49h12",  {tagCircle49h12_create,  tagCircle49h12_destroy}},
        {"tagCustom48h12",  {tagCustom48h12_create,  tagCustom48h12_destroy}},
        {"tagStandard41h12",{tagStandard41h12_create,tagStandard41h12_destroy}},
        {"tagStandard52h13",{tagStandard52h13_create,tagStandard52h13_destroy}},
    };
    return table;
}

// ---------------------------------------------------------------------------
// RAII guard for matd_t*
// ---------------------------------------------------------------------------

struct MatdDeleter {
    void operator()(matd_t *m) const { if (m) matd_destroy(m); }
};
using MatdPtr = std::unique_ptr<matd_t, MatdDeleter>;

// ---------------------------------------------------------------------------
// DetectorConfig
// ---------------------------------------------------------------------------

struct DetectorConfig {
    std::string family = "tag36h11";
    int nthreads = 1;
    int max_hamming = 1;
    float quad_decimate = 2.0f;
    float quad_sigma = 0.0f;
    bool refine_edges = true;
    double decode_sharpening = 0.25;
    bool debug = false;
};

// ---------------------------------------------------------------------------
// Detection  (value copy, owns numpy arrays)
// ---------------------------------------------------------------------------

struct Detection {
    int tag_id;
    std::string family;
    int hamming;
    float decision_margin;
    nb::ndarray<nb::numpy, double, nb::shape<2>> center;
    nb::ndarray<nb::numpy, double, nb::shape<4, 2>> corners;
    nb::ndarray<nb::numpy, double, nb::shape<3, 3>> homography;
};

// ---------------------------------------------------------------------------
// PoseResult
// ---------------------------------------------------------------------------

struct PoseResult {
    nb::ndarray<nb::numpy, double, nb::shape<3, 3>> R;
    nb::ndarray<nb::numpy, double, nb::shape<3, 1>> t;
    double error;
};

// ---------------------------------------------------------------------------
// Helper: matd_t → numpy ndarray (copies data)
// ---------------------------------------------------------------------------

template <size_t R, size_t C>
static nb::ndarray<nb::numpy, double, nb::shape<R, C>> matd_to_ndarray(const matd_t *m) {
    double *buf = new double[R * C];
    std::memcpy(buf, m->data, R * C * sizeof(double));
    nb::capsule owner(buf, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    size_t shape[2] = {R, C};
    return nb::ndarray<nb::numpy, double, nb::shape<R, C>>(buf, 2, shape, owner);
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

class Detector {
public:
    explicit Detector(const DetectorConfig &cfg) {
        auto it = family_table().find(cfg.family);
        if (it == family_table().end())
            throw std::invalid_argument("Unknown tag family: " + cfg.family);

        family_ = it->second.create();
        family_destroy_ = it->second.destroy;

        det_ = apriltag_detector_create();
        det_->nthreads = cfg.nthreads;
        det_->quad_decimate = cfg.quad_decimate;
        det_->quad_sigma = cfg.quad_sigma;
        det_->refine_edges = cfg.refine_edges;
        det_->decode_sharpening = cfg.decode_sharpening;
        det_->debug = cfg.debug;

        apriltag_detector_add_family_bits(det_, family_, cfg.max_hamming);
    }

    ~Detector() {
        if (det_) {
            apriltag_detector_destroy(det_);
            det_ = nullptr;
        }
        if (family_) {
            family_destroy_(family_);
            family_ = nullptr;
        }
    }

    Detector(const Detector &) = delete;
    Detector &operator=(const Detector &) = delete;

    nb::list detect(nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> img,
                     bool copy = false) {
        std::lock_guard<std::mutex> lock(mutex_);

        int32_t h = (int32_t)img.shape(0);
        int32_t w = (int32_t)img.shape(1);

        // The C library's threshold() uses 4×4 tiles and does not handle
        // images smaller than one tile — it indexes im_max/im_min at -1,
        // causing a heap-buffer-overflow.  After quad_decimate is applied
        // the image may shrink further, so the effective minimum depends on
        // the decimation factor.  We guard conservatively here.
        {
            float d = det_->quad_decimate > 1 ? det_->quad_decimate : 1;
            int min_dim = (int)std::ceil(4.0f * d);  // 4 = tile size
            if (w < min_dim || h < min_dim)
                return nb::list();
        }

        // When copy=true, copy image data into a private buffer.  This
        // protects against:
        //  1. apriltag_detector_detect writing into the buffer in-place
        //     (gaussian blur / sharpen when quad_sigma != 0 && quad_decimate == 1)
        //  2. Other Python threads mutating the numpy array during detection.
        // When copy=false (default), we use the numpy buffer directly for
        // performance.  The caller is responsible for ensuring the buffer
        // is not concurrently modified and accepts in-place mutation.
        std::vector<uint8_t> img_copy;
        uint8_t *buf_ptr;
        int32_t stride;

        if (copy) {
            stride = w;
            img_copy.resize(static_cast<size_t>(h) * w);
            const uint8_t *src = (const uint8_t *)img.data();
            int32_t src_stride = (int32_t)img.stride(0);
            if (src_stride == w) {
                std::memcpy(img_copy.data(), src, img_copy.size());
            } else {
                for (int32_t y = 0; y < h; y++)
                    std::memcpy(img_copy.data() + y * w, src + y * src_stride, w);
            }
            buf_ptr = img_copy.data();
        } else {
            stride = (int32_t)img.stride(0);
            buf_ptr = (uint8_t *)img.data();
        }

        // image_u8_t has const fields so cannot be default-constructed in C++.
        // Use aligned storage + memcpy to initialise.
        alignas(image_u8_t) char im_buf[sizeof(image_u8_t)];
        struct { int32_t w, h, s; uint8_t *b; } tmp = {w, h, stride, buf_ptr};
        static_assert(sizeof(tmp) == sizeof(image_u8_t), "layout mismatch");
        std::memcpy(im_buf, &tmp, sizeof(image_u8_t));
        image_u8_t *im = reinterpret_cast<image_u8_t *>(im_buf);

        zarray_t *dets;
        {
            nb::gil_scoped_release release;
            dets = apriltag_detector_detect(det_, im);
        }

        nb::list result;
        for (int i = 0; i < zarray_size(dets); i++) {
            apriltag_detection_t *d;
            zarray_get(dets, i, &d);

            Detection det;
            det.tag_id = d->id;
            det.family = d->family->name;
            det.hamming = d->hamming;
            det.decision_margin = d->decision_margin;

            // center
            {
                double *buf = new double[2];
                buf[0] = d->c[0];
                buf[1] = d->c[1];
                nb::capsule owner(buf, [](void *p) noexcept { delete[] static_cast<double *>(p); });
                size_t shape[1] = {2};
                det.center = nb::ndarray<nb::numpy, double, nb::shape<2>>(buf, 1, shape, owner);
            }

            // corners (4x2)
            {
                double *buf = new double[8];
                for (int j = 0; j < 4; j++) {
                    buf[j * 2 + 0] = d->p[j][0];
                    buf[j * 2 + 1] = d->p[j][1];
                }
                nb::capsule owner(buf, [](void *p) noexcept { delete[] static_cast<double *>(p); });
                size_t shape[2] = {4, 2};
                det.corners = nb::ndarray<nb::numpy, double, nb::shape<4, 2>>(buf, 2, shape, owner);
            }

            // homography (3x3)
            det.homography = matd_to_ndarray<3, 3>(d->H);

            result.append(nb::cast(det));
        }

        apriltag_detections_destroy(dets);
        return result;
    }

    PoseResult estimate_tag_pose_py(const Detection &det, double tagsize,
                                     double fx, double fy, double cx, double cy) {
        std::lock_guard<std::mutex> lock(mutex_);

        // Reconstruct an apriltag_detection_t from the Detection values.
        // All data is copied into local storage — no pointers into Python objects
        // are held past this point.
        apriltag_detection_t c_det;
        std::memset(&c_det, 0, sizeof(c_det));
        c_det.id = det.tag_id;
        c_det.family = family_;

        const double *center_data = (const double *)det.center.data();
        c_det.c[0] = center_data[0];
        c_det.c[1] = center_data[1];

        const double *corners_data = (const double *)det.corners.data();
        for (int j = 0; j < 4; j++) {
            c_det.p[j][0] = corners_data[j * 2 + 0];
            c_det.p[j][1] = corners_data[j * 2 + 1];
        }

        // RAII-managed homography matrix
        MatdPtr H(matd_create(3, 3));
        const double *H_data = (const double *)det.homography.data();
        std::memcpy(H->data, H_data, 9 * sizeof(double));
        c_det.H = H.get();

        apriltag_detection_info_t info;
        info.det = &c_det;
        info.tagsize = tagsize;
        info.fx = fx;
        info.fy = fy;
        info.cx = cx;
        info.cy = cy;

        apriltag_pose_t pose;
        double err;
        {
            nb::gil_scoped_release release;
            err = estimate_tag_pose(&info, &pose);
        }

        // RAII-manage the returned matrices so they are freed even if
        // matd_to_ndarray throws (e.g. on allocation failure).
        MatdPtr pose_R(pose.R);
        MatdPtr pose_t(pose.t);

        PoseResult result;
        result.R = matd_to_ndarray<3, 3>(pose_R.get());
        result.t = matd_to_ndarray<3, 1>(pose_t.get());
        result.error = err;

        return result;
    }

private:
    apriltag_detector_t *det_ = nullptr;
    apriltag_family_t *family_ = nullptr;
    FamilyDestroy family_destroy_ = nullptr;
    std::mutex mutex_;
};

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

NB_MODULE(_apriltag_impl, m) {
    m.doc() = "AprilTag Python bindings (nanobind)";

    nb::class_<DetectorConfig>(m, "DetectorConfig")
        .def(nb::init<>())
        .def_rw("family", &DetectorConfig::family)
        .def_rw("nthreads", &DetectorConfig::nthreads)
        .def_rw("max_hamming", &DetectorConfig::max_hamming)
        .def_rw("quad_decimate", &DetectorConfig::quad_decimate)
        .def_rw("quad_sigma", &DetectorConfig::quad_sigma)
        .def_rw("refine_edges", &DetectorConfig::refine_edges)
        .def_rw("decode_sharpening", &DetectorConfig::decode_sharpening)
        .def_rw("debug", &DetectorConfig::debug)
        .def("__repr__", [](const DetectorConfig &c) {
            return "DetectorConfig(family='" + c.family +
                   "', nthreads=" + std::to_string(c.nthreads) +
                   ", max_hamming=" + std::to_string(c.max_hamming) +
                   ", quad_decimate=" + std::to_string(c.quad_decimate) +
                   ", quad_sigma=" + std::to_string(c.quad_sigma) +
                   ", refine_edges=" + (c.refine_edges ? std::string("True") : std::string("False")) +
                   ", decode_sharpening=" + std::to_string(c.decode_sharpening) +
                   ", debug=" + (c.debug ? std::string("True") : std::string("False")) + ")";
        });

    nb::class_<Detection>(m, "Detection")
        .def_ro("tag_id", &Detection::tag_id)
        .def_ro("family", &Detection::family)
        .def_ro("hamming", &Detection::hamming)
        .def_ro("decision_margin", &Detection::decision_margin)
        .def_prop_ro("center", [](Detection &d) { return d.center; }, nb::rv_policy::copy)
        .def_prop_ro("corners", [](Detection &d) { return d.corners; }, nb::rv_policy::copy)
        .def_prop_ro("homography", [](Detection &d) { return d.homography; }, nb::rv_policy::copy)
        .def("__repr__", [](const Detection &d) {
            return "Detection(family='" + d.family +
                   "', tag_id=" + std::to_string(d.tag_id) +
                   ", hamming=" + std::to_string(d.hamming) + ")";
        });

    nb::class_<PoseResult>(m, "PoseResult")
        .def_prop_ro("R", [](PoseResult &p) { return p.R; }, nb::rv_policy::copy)
        .def_prop_ro("t", [](PoseResult &p) { return p.t; }, nb::rv_policy::copy)
        .def_ro("error", &PoseResult::error)
        .def("__repr__", [](const PoseResult &p) {
            return "PoseResult(error=" + std::to_string(p.error) + ")";
        });

    nb::class_<Detector>(m, "Detector")
        .def("__init__", [](Detector *self,
                            std::string family,
                            int nthreads,
                            int max_hamming,
                            float quad_decimate,
                            float quad_sigma,
                            bool refine_edges,
                            double decode_sharpening,
                            bool debug) {
            DetectorConfig cfg;
            cfg.family = std::move(family);
            cfg.nthreads = nthreads;
            cfg.max_hamming = max_hamming;
            cfg.quad_decimate = quad_decimate;
            cfg.quad_sigma = quad_sigma;
            cfg.refine_edges = refine_edges;
            cfg.decode_sharpening = decode_sharpening;
            cfg.debug = debug;
            new (self) Detector(cfg);
        },
             nb::arg("family") = "tag36h11",
             nb::arg("nthreads") = 1,
             nb::arg("max_hamming") = 1,
             nb::arg("quad_decimate") = 2.0f,
             nb::arg("quad_sigma") = 0.0f,
             nb::arg("refine_edges") = true,
             nb::arg("decode_sharpening") = 0.25,
             nb::arg("debug") = false)
        .def("detect", &Detector::detect, nb::arg("image"), nb::arg("copy") = false)
        .def("estimate_tag_pose", &Detector::estimate_tag_pose_py,
             nb::arg("detection"), nb::arg("tagsize"),
             nb::arg("fx"), nb::arg("fy"), nb::arg("cx"), nb::arg("cy"));
}
