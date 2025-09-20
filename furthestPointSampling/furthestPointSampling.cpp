/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "furthestPointSampling.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::FurthestPointSampling;
using nvinfer1::plugin::FurthestPointSamplingCreator;

// 插件实现
FurthestPointSampling::FurthestPointSampling(int sample) : mSample(sample)
{
    //std::cout<<"FurthestPointSampling"<<std::endl;
}

FurthestPointSampling::FurthestPointSampling(void const* data, size_t length) 
{
    mSample = *static_cast<int const*>(data);
}

FurthestPointSampling::~FurthestPointSampling() {}

// 插件基本信息
char const* FurthestPointSampling::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "furthest_point_sampling"; 
}

char const* FurthestPointSampling::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int FurthestPointSampling::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 1; 
}

nvinfer1::DimsExprs FurthestPointSampling::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    PLUGIN_ASSERT(outputIndex == 0 && nbInputs == 2);
    
    // 构建输出维度: (B, M)
    nvinfer1::DimsExprs outputDims;
    outputDims.nbDims = 2;
    
    // 第一个维度为批次大小 B (与输入保持一致)
    outputDims.d[0] = exprBuilder.constant(static_cast<int>(inputs[0].d[0]->getConstantValue()));
    outputDims.d[1] = exprBuilder.constant(mSample);
    return outputDims;
}

// 初始化
int FurthestPointSampling::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void FurthestPointSampling::terminate() noexcept {}

// 执行核函数
int FurthestPointSampling::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {
        // 校验输入维度数量（点云输入应为3维: [B, N, 3]）
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 3);
        // 校验输入数据类型（点云应为float类型）
        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFLOAT);
        // 校验采样点数输入类型（应为int64类型）
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kINT32);

        // 从输入描述符获取批次大小B和点数量N
        int B = inputDesc[0].dims.d[0];       // 批次大小
        int N = inputDesc[0].dims.d[1];       // 每个批次的点数量
        // 校验点坐标维度是否为3（x, y, z）
        PLUGIN_ASSERT(inputDesc[0].dims.d[2] == 3);

        // 计算所需的内存大小N * B * sizeof(float)用于存储距离
        if (workspace == nullptr)
            return -1;

        cudaError_t err = cudaMemset(workspace, 1e10, B * N * sizeof(float));
        if (err != cudaSuccess) 
            return -1;

        // 输入点云数据(B, N, 3)，输出索引(B, M)
        const float* points = static_cast<const float*>(inputs[0]);;   
        int* idxs = static_cast<int*>(outputs[0]);
        float* temp = static_cast<float*>(workspace);  // 临时距离缓存

        // const int* inputs1 = static_cast<const int*>(inputs[1]);
        // int* h_inputs1 = new int;
        // cudaMemcpy(h_inputs1, inputs1, sizeof(int), cudaMemcpyDeviceToHost);
        // mSample = h_inputs1[0];

        // 调用CUDA核函数执行最远点采样
        furthest_point_sampling_kernel_wrapper(B, N, mSample, points, temp, idxs, stream);
        return STATUS_SUCCESS;
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return -1;
}

// 工作空间大小
size_t FurthestPointSampling::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    try
    {
        // 验证输入数量和点云输入维度
        PLUGIN_ASSERT(nbInputs == 2);
        PLUGIN_ASSERT(inputs[0].dims.nbDims == 3);  // 点云输入格式为 (B, N, 3)
        
        // 提取批次大小B和点数量N
        int B = inputs[0].dims.d[0];  // 批次大小
        int N = inputs[0].dims.d[1];  // 每个批次的点数量
        
        // 工作空间用于存储每个点到已选点集的最小距离，每个批次需要N个float类型的缓存
        // 总大小 = 批次大小 * 每个批次的点数量 * float类型字节数
        return static_cast<size_t>(B * N * sizeof(float));
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return 0;
}

// 输出数据类型：索引为INT32
DataType FurthestPointSampling::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    PLUGIN_ASSERT(index == 0 && nbInputs == 2);
    return DataType::kINT32;
}

// 支持的格式：输入float32，输出int32，均为线性格式
bool FurthestPointSampling::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
{
    //std::cout << "supportsFormatCombination" << std::endl;
    // 插件有2个输入和1个输出
    PLUGIN_ASSERT(pos < nbInputs + nbOutputs);

    // 输入0：点云数据 (B, N, 3)，要求float类型 + 线性格式
    if (pos == 0)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    // 输入1：采样点数，要求int64类型 + 线性格式
    else if (pos == 1)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    // 输出0：采样索引，要求int32类型 + 线性格式
    else if (pos == 2)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }

    return false;
}

void FurthestPointSampling::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
		const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept
{
    //std::cout<<"configurePlugin"<<std::endl;
    try 
    {
        PLUGIN_ASSERT(nbInputs == 2 && nbOutputs == 1); // 确认2个输入和1个输出
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 序列化：仅需保存采样点数
size_t FurthestPointSampling::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
    return sizeof(int); 
}

void FurthestPointSampling::serialize(void* buffer) const noexcept 
{
    //std::cout<<"serialize"<<std::endl;
    //memcpy(buffer, &mNumSamples, sizeof(int));  // 此处参数为void*，与修正后的头文件匹配
    *static_cast<int*>(buffer) = mSample;
}


// 克隆插件
nvinfer1::IPluginV2DynamicExt* FurthestPointSampling::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new FurthestPointSampling(mSample);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void FurthestPointSampling::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void FurthestPointSampling::setPluginNamespace(char const* pluginNamespace) noexcept 
{ 
    //std::cout<<"setPluginNamespace"<<std::endl;
    try
    {
        mPluginNamespace = pluginNamespace;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}

char const* FurthestPointSampling::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection FurthestPointSamplingCreator::mFC{};
std::vector<PluginField> FurthestPointSamplingCreator::mPluginAttributes;

FurthestPointSamplingCreator::FurthestPointSamplingCreator() 
{
    //std::cout<<"FurthestPointSamplingCreator"<<std::endl;
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr", nullptr, nvinfer1::PluginFieldType::kINT32));
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* FurthestPointSamplingCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "furthest_point_sampling"; 
}

char const* FurthestPointSamplingCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* FurthestPointSamplingCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* FurthestPointSamplingCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
{
    //std::cout<<"createPlugin"<<std::endl;
    try 
    {
        int sample = 0;  // 默认值
        // 遍历字段集合，查找名为 "num_samples" 的参
        for (int i = 0; i < fc->nbFields; ++i) {
            const PluginField& field = fc->fields[i];
            if (strcmp(field.name, "attr") == 0) {
                // 验证参数类型和维度（确保是 int32 标量）
                if (field.type == PluginFieldType::kINT32) {
                    sample = *static_cast<const int*>(field.data);
                }
            }
        }
       // std::cout<<"numSamples: "<<numSamples<<std::endl;
        return new FurthestPointSampling(sample);
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* FurthestPointSamplingCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new FurthestPointSampling(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void FurthestPointSamplingCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* FurthestPointSamplingCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}