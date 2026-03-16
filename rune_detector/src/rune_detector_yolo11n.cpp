#include "rune_detector/rune_detector_yolo11n.hpp"

#include "rune_detector/types.hpp"

#include <opencv2/dnn.hpp>  // 仅用于 blobFromImage 预处理
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cctype>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>

// ============= Debug 宏定义 =============
// 在编译时通过 -DENABLE_RUNE_DETECTOR_DEBUG 启用详细日志
#ifdef ENABLE_RUNE_DETECTOR_DEBUG
    #define RUNE_DEBUG(msg)                                                                          \
        do {                                                                                         \
            std::ostringstream _oss;                                                                 \
            _oss << msg;                                                                             \
            std::cout << "[rune_detector_yolo11n] " << _oss.str() << std::endl;                    \
        } while (0)
#else
    #define RUNE_DEBUG(msg) ((void)0)  // 编译时完全移除
#endif
#define RUNE_INFO(msg)                                                                               \
    do {                                                                                             \
        std::ostringstream _oss;                                                                     \
        _oss << msg;                                                                                 \
        std::cout << "[rune_detector_yolo11n] " << _oss.str() << std::endl;                        \
    } while (0)
#define RUNE_WARN(msg)                                                                               \
    do {                                                                                             \
        std::ostringstream _oss;                                                                     \
        _oss << msg;                                                                                 \
        std::cerr << "[rune_detector_yolo11n] Warning: " << _oss.str() << std::endl;               \
    } while (0)
#define RUNE_ERROR(msg)                                                                              \
    do {                                                                                             \
        std::ostringstream _oss;                                                                     \
        _oss << msg;                                                                                 \
        std::cerr << "[rune_detector_yolo11n] Error: " << _oss.str() << std::endl;                 \
    } while (0)


namespace rm_auto_aim {

namespace {

// ============= 辅助函数和工具类实现 =============

// 简单的 Sigmoid 实现
inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

std::vector<cv::Point2f> build_final_keypoints(
        const std::vector<cv::Point2f> &model_keypoints,
        const std::vector<bool> &good_enough) {
    std::vector<cv::Point2f> final_kps = model_keypoints;
    std::vector<size_t> missindex1;
    std::vector<size_t> missindex2;
    missindex1.reserve(4);
    missindex2.reserve(4);

    for (size_t i = 0; i < model_keypoints.size(); ++i) {
        if (good_enough[i]) {
            continue;
        }
        final_kps[i] = cv::Point2f(0.0f, 0.0f);
        if (i == 0 || i == 7 || i == 3 || i == 4) {
            missindex1.push_back(i);
        } else if (i == 1 || i == 2 || i == 5 || i == 6) {
            missindex2.push_back(i);
        }
    }

    if (missindex1.size() == 1) {
        const size_t idx = missindex1[0];
        if (idx == 0) {
            final_kps[0] = model_keypoints[7] + model_keypoints[3] - model_keypoints[4];
        } else if (idx == 7) {
            final_kps[7] = model_keypoints[0] - model_keypoints[3] + model_keypoints[4];
        } else if (idx == 3) {
            final_kps[3] = model_keypoints[4] + model_keypoints[0] - model_keypoints[7];
        } else if (idx == 4) {
            final_kps[4] = model_keypoints[3] - model_keypoints[0] + model_keypoints[7];
        }
    } else if (missindex1.size() >= 2) {
        std::cerr << "臂底、臂顶四个点中至少两个点置信度过低，无法修复" << std::endl;
    }

    if (missindex2.size() == 1) {
        const size_t idx = missindex2[0];
        if (idx == 1) {
            final_kps[1] = model_keypoints[2] - model_keypoints[5] + model_keypoints[6];
        } else if (idx == 2) {
            final_kps[2] = model_keypoints[1] + model_keypoints[5] - model_keypoints[6];
        } else if (idx == 5) {
            final_kps[5] = model_keypoints[6] - model_keypoints[1] + model_keypoints[2];
        } else if (idx == 6) {
            final_kps[6] = model_keypoints[5] + model_keypoints[1] - model_keypoints[2];
        }
    } else if (missindex2.size() >= 2) {
        std::cerr << "击打左、击打右四个点中至少两个点置信度过低，无法修复" << std::endl;
    }

    return final_kps;
}

}  // namespace (anonymous)

Detector::Detector(const std::string &model_path, const RuneDetectorConfig& config)
        : env_(ORT_LOGGING_LEVEL_WARNING, "rune_detector_yolo11n"),
          config_(config),
          output_decoder_(std::make_unique<RuneOutputDecoder>(config)) {
    // 配置 SessionOptions（默认 CPU，可按参数启用 OpenVINO EP）
    const int intra_threads = config_.intra_threads > 0 ? config_.intra_threads : 1;
    session_options_.SetIntraOpNumThreads(intra_threads);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    std::string ep = config_.execution_provider;
    std::transform(ep.begin(), ep.end(), ep.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

    bool try_openvino = (ep == "GPU" || ep == "AUTO" || ep == "OPENVINO" ||
                         ep == "GPU_FP16" || ep == "GPU_FP32" ||
                         ep == "CPU_FP16" || ep == "CPU_FP32");
    if (try_openvino) {
        OrtOpenVINOProviderOptions ov_options;
        if (ep == "GPU" || ep == "AUTO" || ep == "OPENVINO") {
            ov_options.device_type = "GPU_FP16";
        } else {
            ov_options.device_type = ep.c_str();
        }

        OrtStatus* ov_status =
            Ort::GetApi().SessionOptionsAppendExecutionProvider_OpenVINO(session_options_, &ov_options);
        if (ov_status != nullptr) {
            const char* err_msg = Ort::GetApi().GetErrorMessage(ov_status);
            RUNE_WARN("OpenVINO EP unavailable, fallback to CPU. reason="
                      << (err_msg ? err_msg : "unknown"));
            Ort::GetApi().ReleaseStatus(ov_status);
        } else {
            RUNE_INFO("OpenVINO EP enabled, device=" << ov_options.device_type);
        }
    } else {
        RUNE_INFO("Using ONNX Runtime CPU EP");
    }

    try {
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);
    } catch (const Ort::Exception &e) {
        throw std::runtime_error(std::string("ONNX Runtime 无法加载模型: ") + e.what());
    }

    if (!session_) {
        throw std::runtime_error("ONNX Runtime Session 创建失败");
    }

    // 读取输入信息（假设只有一个输入: images: [1,3,640,640]）
    Ort::AllocatorWithDefaultOptions allocator;
    size_t num_inputs = session_->GetInputCount();
    input_names_.clear();
    input_shape_.clear();
    for (size_t i = 0; i < num_inputs; ++i) {
        Ort::AllocatedStringPtr name = session_->GetInputNameAllocated(i, allocator);
        input_names_.emplace_back(name.get());

        Ort::TypeInfo type_info = session_->GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        input_shape_ = tensor_info.GetShape();  // 保存最后一个输入的 shape（通常只有一个输入）
    }

        // 读取输出信息，并找出严格匹配当前模型语义的输出 head。
        // 当前约定：C = bbox(4) + class(2) + kpt(8*3) = 30。
    size_t num_outputs = session_->GetOutputCount();
    output_names_.clear();
    kpt_output_index_ = static_cast<size_t>(-1);
        const int expected_channels =
            config_.expected_bbox_channels + config_.expected_class_count + config_.expected_kpt_count * 3;
        int best_channel_gap = std::numeric_limits<int>::max();

    for (size_t i = 0; i < num_outputs; ++i) {
        Ort::AllocatedStringPtr name = session_->GetOutputNameAllocated(i, allocator);
        output_names_.emplace_back(name.get());

        Ort::TypeInfo out_type = session_->GetOutputTypeInfo(i);
        auto tensor_info = out_type.GetTensorTypeAndShapeInfo();
        auto shape = tensor_info.GetShape();

        RUNE_DEBUG("Output " << i << " name=" << output_names_.back());

        if (shape.size() != 3 || shape[1] <= 0) {
            continue;
        }

        const int ch = static_cast<int>(shape[1]);
        const int gap = std::abs(ch - expected_channels);

        // 优先精确匹配通道数；若无精确匹配，选最接近期望值的 3D 输出。
        if (gap < best_channel_gap) {
            best_channel_gap = gap;
            kpt_output_index_ = i;
        }
    }

    if (kpt_output_index_ == static_cast<size_t>(-1)) {
        throw std::runtime_error("未在 ONNX 模型中找到有效 3D 输出 head");
    }
    if (best_channel_gap != 0) {
        RUNE_WARN("输出通道与期望不完全一致，使用最接近 head。expected="
                  << expected_channels << " gap=" << best_channel_gap);
    }

    // 使用带解码的 ONNX 输出，不需要预计算 anchor 网格
}

std::vector<float> Detector::preprocess(const cv::Mat &src_img,
                                                                                 EnemyColor detect_color,
                                                                                 cv::Size &network_input_size) const {
    cv::Mat processed = src_img.clone();

    (void)detect_color;

    if (processed.empty()) {
        return {};
    }

    // 模型输入尺寸从 ONNX 输入 shape 读取，若不可用则回退到 640x640
    int target_w = 640;
    int target_h = 640;
    if (input_shape_.size() == 4) {
        const int64_t h = input_shape_[2];
        const int64_t w = input_shape_[3];
        if (h > 0 && w > 0) {
            target_h = static_cast<int>(h);
            target_w = static_cast<int>(w);
        }
    }
    const int orig_w = processed.cols;
    const int orig_h = processed.rows;

    float r = std::min(static_cast<float>(target_w) / static_cast<float>(orig_w),
                       static_cast<float>(target_h) / static_cast<float>(orig_h));
    int new_unpad_w = static_cast<int>(std::round(orig_w * r));
    int new_unpad_h = static_cast<int>(std::round(orig_h * r));

    cv::Mat resized;
    cv::resize(processed, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);

    float dw = static_cast<float>(target_w - new_unpad_w) * 0.5f;
    float dh = static_cast<float>(target_h - new_unpad_h) * 0.5f;

    int top = static_cast<int>(std::round(dh - 0.1f));
    int bottom = static_cast<int>(std::round(dh + 0.1f));
    int left = static_cast<int>(std::round(dw - 0.1f));
    int right = static_cast<int>(std::round(dw + 0.1f));

    cv::Mat padded;
    cv::copyMakeBorder(resized,
                       padded,
                       top,
                       bottom,
                       left,
                       right,
                       cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));

    // BGR -> RGB, 归一化到 [0,1]，并转换为 NCHW float 向量
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    network_input_size = cv::Size(target_w, target_h);

    std::vector<float> input_tensor(static_cast<size_t>(3 * target_h * target_w));
    std::vector<cv::Mat> channels(3);
    for (int c = 0; c < 3; ++c) {
        channels[c] = cv::Mat(target_h, target_w, CV_32F, input_tensor.data() + c * target_h * target_w);
    }
    cv::split(rgb, channels.data());

    return input_tensor;
}

std::vector<RuneObject> Detector::detectRune(const cv::Mat &src_img,
                                                                                         EnemyColor detect_color) {
    std::vector<RuneObject> results;

    if (src_img.empty() || !session_) {
        return results;
    }

    cv::Size orig_size = src_img.size();
    cv::Size net_size;
    std::vector<float> input_data = preprocess(src_img, detect_color, net_size);
    if (input_data.empty()) {
        return results;
    }

    // 创建 ONNX Runtime 输入张量
    std::array<int64_t, 4> input_dims = {1, 3, net_size.height, net_size.width};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator,
                                                                                                                OrtMemType::OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_data.data(), input_data.size(), input_dims.data(), input_dims.size());

    const char *input_name_cstr = input_names_.empty() ? "images" : input_names_[0].c_str();
    const char *kpt_output_name_cstr = output_names_[kpt_output_index_].c_str();

    const char *input_names[] = {input_name_cstr};
    const char *output_names[] = {kpt_output_name_cstr};

    std::vector<Ort::Value> ort_inputs;
    ort_inputs.emplace_back(std::move(input_tensor));

    std::vector<Ort::Value> ort_outputs;
    try {
        ort_outputs = session_->Run(Ort::RunOptions{},
                                                                input_names,
                                                                ort_inputs.data(),
                                                                ort_inputs.size(),
                                                                output_names,
                                                                1);
    } catch (const Ort::Exception &e) {
        std::cerr << "ONNX Runtime 推理失败: " << e.what() << std::endl;
        return results;
    }

    if (ort_outputs.empty()) {
        return results;
    }

    return postprocess(ort_outputs, orig_size, net_size);
}

std::vector<RuneObject> Detector::postprocess(const std::vector<Ort::Value> &output_tensors,
                                                                                            const cv::Size &original_img_size,
                                                                                            const cv::Size &network_input_size) const {
    std::vector<RuneObject> results;

    const Ort::Value &kpt_tensor = output_tensors[0];
    auto tensor_info = kpt_tensor.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = tensor_info.GetShape();

    if (shape.size() != 3 || shape[0] != 1) {
        RUNE_ERROR("关键点输出形状不符合预期");
        return results;
    }

    const int num_channels = static_cast<int>(shape[1]);
    const int num_anchors = shape[2];
    const float *data = kpt_tensor.GetTensorData<float>();

    // 验证通道格式
    const int num_box_channels = config_.expected_bbox_channels;
    const int num_classes = config_.expected_class_count;
    const int min_required_channels = num_box_channels + num_classes + config_.expected_kpt_count * 3;
    if (num_channels < min_required_channels) {
        RUNE_ERROR("输出通道不足，num_channels=" << num_channels
                                                 << " required=" << min_required_channels);
        return results;
    }

    RUNE_DEBUG("Output Channels=" << num_channels << " Box=" << num_box_channels
                                   << " Classes=" << num_classes
                                   << " KptsChannels="
                                   << (num_channels - num_box_channels - num_classes));

    if (num_anchors <= 0) {
        RUNE_ERROR("关键点输出的 anchor 数量为 0");
        return results;
    }

    // 按类别分别选择 top-1 anchor（无 NMS，高性能路径）
    int64_t best_r_anchor = -1;
    float best_r_score = -1.0f;
    int64_t best_fan_anchor = -1;
    float best_fan_score = -1.0f;

    const int ch_cls0 = num_box_channels + 0;  // R-tag
    const int ch_cls1 = num_box_channels + 1;  // Fan

    for (int64_t a = 0; a < num_anchors; ++a) {
        float s0 = data[ch_cls0 * num_anchors + a];
        if (s0 > best_r_score) {
            best_r_score = s0;
            best_r_anchor = a;
        }
        float s1 = data[ch_cls1 * num_anchors + a];
        if (s1 > best_fan_score) {
            best_fan_score = s1;
            best_fan_anchor = a;
        }
    }

    // 验证扇叶置信度
    if (best_fan_score < config_.class_conf_threshold) {
        RUNE_DEBUG("Fan score too low: " << best_fan_score);
        return results;
    }
    RUNE_DEBUG("Best Fan Score=" << best_fan_score << " Best R Score=" << best_r_score);

    const auto scaling = CoordinateScaler::computeScaling(original_img_size, network_input_size);

    // 使用 output decoder 解码关键点
    auto decode_result = output_decoder_->decodeKeypoints(
        data, num_anchors, num_channels, best_fan_anchor, best_r_anchor);
    
    if (!decode_result.is_valid) {
        std::cerr << "[rune_detector_yolo11n] Warning: Failed to decode keypoints" << std::endl;
        return results;
    }

    std::vector<cv::Point2f> model_keypoints = decode_result.keypoints;
    std::vector<bool> good_enough = decode_result.good_enough;

    // 使用 CoordinateScaler 进行坐标缩放（简化版本）
    RUNE_DEBUG("Scaling r=" << scaling.r << " dw=" << scaling.dw << " dh=" << scaling.dh);

    // 将网络坐标映射到原始图像坐标
    for (int i = 0; i < 9; ++i) {
        model_keypoints[i] = CoordinateScaler::mapToOriginal(model_keypoints[i], scaling);
    }

    // 构建最终的关键点（修复缺失点）
    std::vector<cv::Point2f> final_kps = build_final_keypoints(model_keypoints, good_enough);
    
    // 转换为接口层格式（7个点）
    std::vector<cv::Point2f> interface_keypoints = switchToOriginalMessage(final_kps);

    if (interface_keypoints.size() == 7) {
        RuneObject obj;
        const cv::Point2f &r_center = interface_keypoints[0];
        const float img_w = static_cast<float>(original_img_size.width);
        const float img_h = static_cast<float>(original_img_size.height);
        const bool r_inside = (r_center.x >= 0.0f && r_center.x < img_w && 
                              r_center.y >= 0.0f && r_center.y < img_h);

        obj.pts.arm_bottom = interface_keypoints[1];
        obj.pts.arm_top = interface_keypoints[2];

        if (!r_inside) {
            // R 中心异常，尝试从其他点重建
            cv::Point2f fallback_center = 
                    obj.pts.arm_bottom + (obj.pts.arm_bottom - obj.pts.arm_top) * 0.5f;
            bool fallback_inside = (fallback_center.x >= 0.0f && fallback_center.x < img_w &&
                                   fallback_center.y >= 0.0f && fallback_center.y < img_h);

            if (!fallback_inside) {
                const cv::Point2f center_4_7 = 
                        (interface_keypoints[3] + interface_keypoints[4] +
                         interface_keypoints[5] + interface_keypoints[6]) * 0.25f;
                const cv::Point2f arm_bottom_rebuild = obj.pts.arm_top - 
                        (center_4_7 - obj.pts.arm_top) * 1.20f;
                const cv::Point2f center_rebuild = 
                        arm_bottom_rebuild + (arm_bottom_rebuild - obj.pts.arm_top) * 0.5f;

                if (arm_bottom_rebuild.x >= 0.0f && arm_bottom_rebuild.x < img_w &&
                    arm_bottom_rebuild.y >= 0.0f && arm_bottom_rebuild.y < img_h &&
                    center_rebuild.x >= 0.0f && center_rebuild.x < img_w &&
                    center_rebuild.y >= 0.0f && center_rebuild.y < img_h) {
                    
                    obj.pts.arm_bottom = arm_bottom_rebuild;
                    obj.pts.arm_top = interface_keypoints[2];
                    fallback_center = center_rebuild;
                    fallback_inside = true;
                    std::cerr << "[rune_detector_yolo11n] Warning: R center out of image, use rebuilt arm geometry" << std::endl;
                }
            }

            if (fallback_inside) {
                obj.pts.r_center = fallback_center;
            } else {
                std::cerr << "[rune_detector_yolo11n] Warning: R center out of image, fallback invalid, set to (0,0)" << std::endl;
                obj.pts.r_center = cv::Point2f(0.0f, 0.0f);
            }
        } else {
            obj.pts.r_center = r_center;
        }

        obj.pts.hit_bottom = interface_keypoints[3];
        obj.pts.hit_left = interface_keypoints[4];
        obj.pts.hit_top = interface_keypoints[5];
        obj.pts.hit_right = interface_keypoints[6];
        obj.type = RuneType::ACTIVATED;
        results.push_back(obj);
    }

    return results;
}

std::vector<cv::Point2f> Detector::switchToOriginalMessage(
        const std::vector<cv::Point2f> &model_result) const {
    std::vector<cv::Point2f> originalmessage;
    originalmessage.reserve(7);

    if (model_result.size() != 9) {
        std::cerr << "关键点缺失: 需要9个，实际 " << model_result.size() << std::endl;
        return originalmessage;
    }

    // 根据新的 9->7 映射规则：
    // 记 9 个模型关键点为 m0..m8（model_result[0..8]），其中 m8 为第一个点（R 中心）。
    // 第 3、4 个点为 m0 和 m7 的中点；
    // 第 5 个点为 m1 和 m2 的中点；
    // 第 6 个点为 m3 和 m4 的中点；
    // 第 7 个点为 m5 和 m6 的中点；
    // 第 2 个点由 center_4_7 与 p1 的差向量修正得到，当前实现系数为 0.85。

    const cv::Point2f &m0 = model_result[0];
    const cv::Point2f &m1 = model_result[1];
    const cv::Point2f &m2 = model_result[2];
    const cv::Point2f &m3 = model_result[3];
    const cv::Point2f &m4 = model_result[4];
    const cv::Point2f &m5 = model_result[5];
    const cv::Point2f &m6 = model_result[6];
    const cv::Point2f &m7 = model_result[7];
    const cv::Point2f &m8 = model_result[8];

    // 1-based 第 1 个点：直接取 m8
    cv::Point2f p1 = m8;

    // 1-based 第 3/4/5/6/7 个点：若干中点
    cv::Point2f p3((m0.x + m7.x) / 2.0f, (m0.y + m7.y) / 2.0f);  // m0,m7 中点
    cv::Point2f p4 = p3;                                         // 第 3、4 相同
    cv::Point2f p5((m1.x + m2.x) / 2.0f, (m1.y + m2.y) / 2.0f);  // m1,m2 中点
    cv::Point2f p6((m3.x + m4.x) / 2.0f, (m3.y + m4.y) / 2.0f);  // m3,m4 中点
    cv::Point2f p7((m5.x + m6.x) / 2.0f, (m5.y + m6.y) / 2.0f);  // m5,m6 中点

    // 1-based 第 4~7 个点的几何中心
    cv::Point2f center_4_7 = (p4 + p5 + p6 + p7) * 0.25f;

    // 1-based 第 2 个点：按当前实现系数 0.85 进行几何修正
    cv::Point2f diff = center_4_7 - p1;
    cv::Point2f p2 = p6 - diff * 0.85f;

    // 按 1-based 顺序 [1..7] 依次输出为 [0..6]
    std::vector<cv::Point2f> out;
    out.reserve(7);
    out.push_back(p1);  // 第 1 个点（m8）
    out.push_back(p2);  // 第 2 个点
    out.push_back(p3);  // 第 3 个点
    out.push_back(p4);  // 第 4 个点
    out.push_back(p5);  // 第 5 个点
    out.push_back(p6);  // 第 6 个点
    out.push_back(p7);  // 第 7 个点

    return out;
}

// ============= RuneOutputDecoder 实现 =============
RuneOutputDecoder::RuneOutputDecoder(const RuneDetectorConfig& config)
    : config_(config) {}

RuneOutputDecoder::DecodeResult RuneOutputDecoder::decodeKeypoints(
    const float* data,
    int64_t num_anchors,
    int num_channels,
    int64_t best_fan_anchor,
    int64_t best_r_anchor) {
    
    DecodeResult result;
    result.keypoints.resize(9, cv::Point2f(0, 0));
    result.good_enough.resize(9, false);
    
    const int num_box_channels = config_.expected_bbox_channels;
    const int num_classes = config_.expected_class_count;
    int num_kpts_in_model = (num_channels - num_box_channels - num_classes) / 3;
    
    if (num_kpts_in_model <= 0) {
        std::cerr << "[rune_detector_yolo11n] Warning: Invalid keypoint count: " << num_kpts_in_model << std::endl;
        return result;
    }
    
    int kpt_start_decode = num_box_channels + num_classes;
    
    // 解码 Fan 的关键点 (0..7)
    for (int i = 0; i < num_kpts_in_model && i < 8; ++i) {
        const int ch_x = kpt_start_decode + i * 3 + 0;
        const int ch_y = kpt_start_decode + i * 3 + 1;
        const int ch_conf = kpt_start_decode + i * 3 + 2;
        
        float raw_x = data[ch_x * num_anchors + best_fan_anchor];
        float raw_y = data[ch_y * num_anchors + best_fan_anchor];
        float conf = sigmoid(data[ch_conf * num_anchors + best_fan_anchor]);
        
        result.keypoints[i] = cv::Point2f(raw_x, raw_y);
        
        if (conf >= config_.kpt_conf_threshold) {
            result.good_enough[i] = true;
        }
    }
    
    // 特殊处理：使用 R-tag bbox center 作为第 9 个点
    if (best_r_anchor != -1) {
        const int ch_cx = 0;
        const int ch_cy = 1;
        
        float r_cx = data[ch_cx * num_anchors + best_r_anchor];
        float r_cy = data[ch_cy * num_anchors + best_r_anchor];
        
        result.keypoints[8] = cv::Point2f(r_cx, r_cy);
        result.good_enough[8] = true;
    } else {
        result.good_enough[8] = false;
    }
    
    result.is_valid = true;
    return result;
}

// ============= CoordinateScaler 实现 =============
CoordinateScaler::ScalingParams CoordinateScaler::computeScaling(
    const cv::Size& original_size,
    const cv::Size& network_size) {
    
    ScalingParams params;
    
    const float orig_w = static_cast<float>(original_size.width);
    const float orig_h = static_cast<float>(original_size.height);
    const float target_w = static_cast<float>(network_size.width);
    const float target_h = static_cast<float>(network_size.height);
    
    // 计算缩放比例（保持宽高比）
    params.r = std::min(target_w / orig_w, target_h / orig_h);
    
    // 计算 unpadded 尺寸
    params.new_unpad_w = std::round(orig_w * params.r);
    params.new_unpad_h = std::round(orig_h * params.r);
    
    // 计算 padding 偏移
    params.dw = (target_w - params.new_unpad_w) * 0.5f;
    params.dh = (target_h - params.new_unpad_h) * 0.5f;
    
    return params;
}

cv::Point2f CoordinateScaler::mapToOriginal(
    const cv::Point2f& network_point,
    const ScalingParams& scaling) {
    
    // 简化版本：直接从网络坐标映射到原始坐标
    // 移除 padding，然后缩放
    const float x_original = (network_point.x - scaling.dw) / scaling.r;
    const float y_original = (network_point.y - scaling.dh) / scaling.r;
    
    return cv::Point2f(x_original, y_original);
}

}  // namespace rm_auto_aim