#ifndef RUNE_DETECTOR_YOLO11N_HPP
#define RUNE_DETECTOR_YOLO11N_HPP

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <memory>

namespace rm_auto_aim {

struct RuneObject;
enum class EnemyColor;

// ============= 配置结构体 =============
// 参数化硬编码值，支持多模型配置
struct RuneDetectorConfig {
    // 关键点置信度阈值
    float kpt_conf_threshold = 0.25f;
    
    // 类别置信度阈值
    float class_conf_threshold = 0.35f;
    
    // 坐标容差（相对于 unpadded 尺寸的百分比）
    float tolerance_w_factor = 0.05f;
    float tolerance_w_min = 4.0f;
    
    // 模型相关配置
    int expected_bbox_channels = 4;
    int expected_class_count = 2;
    int expected_kpt_count = 8;

    // 推理后端配置（第 1 步先打通参数，不改变执行逻辑）
    std::string execution_provider = "CPU";
    int intra_threads = 1;
};

// ============= 输出解析器 =============
// 结构化 YOLO11 模型的输出解析逻辑
class RuneOutputDecoder {
public:
    struct DecodeResult {
        std::vector<cv::Point2f> keypoints;  // 9个关键点
        std::vector<bool> good_enough;       // 置信度标记
        bool is_valid = false;
    };
    
    explicit RuneOutputDecoder(const RuneDetectorConfig& config);
    
    DecodeResult decodeKeypoints(
        const float* data,
        int64_t num_anchors,
        int num_channels,
        int64_t best_fan_anchor,
        int64_t best_r_anchor);

private:
    RuneDetectorConfig config_;
};

// ============= 坐标缩放器 =============
class CoordinateScaler {
public:
    struct ScalingParams {
        float r;              // 缩放比例
        float new_unpad_w;    // Unpad 后的宽
        float new_unpad_h;    // Unpad 后的高
        float dw, dh;         // Padding 偏移
    };
    
    // 计算缩放参数
    static ScalingParams computeScaling(
        const cv::Size& original_size,
        const cv::Size& network_size);
    
    // 将网络输出坐标映射到原始图像坐标（简化版）
    static cv::Point2f mapToOriginal(
        const cv::Point2f& network_point,
        const ScalingParams& scaling);
};

class Detector {
public:
    // 构造函数：仅加载模型，解析输入输出信息
    explicit Detector(const std::string& model_path, 
                     const RuneDetectorConfig& config = RuneDetectorConfig());
    ~Detector() = default;
    
    // 主检测函数：运行推理并返回检测结果
    std::vector<RuneObject> detectRune(const cv::Mat& src_img, EnemyColor detect_color);

private:
    // ONNX Runtime 核心对象
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    
    // 配置
    RuneDetectorConfig config_;
    
    // 输出解析器
    std::unique_ptr<RuneOutputDecoder> output_decoder_;
    
    // 模型信息
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<int64_t> input_shape_; // 如 {1, 3, 640, 640}
    size_t kpt_output_index_;
    
    // 内部辅助函数
    std::vector<float> preprocess(const cv::Mat& src_img, 
                                 EnemyColor detect_color,
                                 cv::Size& network_input_size) const;
    
    std::vector<RuneObject> postprocess(
        const std::vector<Ort::Value>& output_tensors,
        const cv::Size& original_img_size,
        const cv::Size& network_input_size) const;
    
    std::vector<cv::Point2f> switchToOriginalMessage(
        const std::vector<cv::Point2f>& model_result) const;
};

}  // namespace rm_auto_aim

#endif // RUNE_DETECTOR_YOLO11N_HPP