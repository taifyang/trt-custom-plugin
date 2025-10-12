/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "furthestSampling.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::FurthestSampling;
using nvinfer1::plugin::FurthestSamplingCreator;

// 插件实现
FurthestSampling::FurthestSampling(int sample) : mSample(sample)
{
    //std::cout<<"FurthestSampling"<<std::endl;
}

FurthestSampling::FurthestSampling(void const* data, size_t length) 
{
    mSample = *static_cast<int const*>(data);
}

FurthestSampling::~FurthestSampling() {}

// 插件基本信息
char const* FurthestSampling::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "furthestsampling"; 
}

char const* FurthestSampling::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int FurthestSampling::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 1; 
}

nvinfer1::DimsExprs FurthestSampling::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    PLUGIN_ASSERT(outputIndex == 0 && nbInputs == 3);
    
    // 构建输出维度
    nvinfer1::DimsExprs outputDims;
    outputDims.nbDims = 1;
    outputDims.d[0] = exprBuilder.constant(mSample);
    return outputDims;
}

// 初始化
int FurthestSampling::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void FurthestSampling::terminate() noexcept {}

// 执行核函数
int FurthestSampling::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 2);
        PLUGIN_ASSERT(inputDesc[1].dims.nbDims == 1);
        PLUGIN_ASSERT(inputDesc[2].dims.nbDims == 0);

        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFLOAT);
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kINT32);
        PLUGIN_ASSERT(inputDesc[2].type == nvinfer1::DataType::kINT32);
        PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kINT32);

        // 解析输入维度
        const int total_points = inputDesc[0].dims.d[0];    
        PLUGIN_ASSERT(inputDesc[0].dims.d[1] == 3);  // 确保是3D点云

        // 解析输入输出指针
        const float* xyz = static_cast<const float*>(inputs[0]);       
        const int* offset = static_cast<const int*>(inputs[1]);        
        const int* new_offset = static_cast<const int*>(inputs[2]);   
        int* idx = static_cast<int*>(outputs[0]);   

        const int b = inputDesc[1].dims.d[0]; 
        int n_max = mSample;

        for(int i=1; i<b; i++)
        {
            n_max = std::max(offset[i] - offset[i-1], n_max);
        }                  
        cudaMemset(workspace, 1e10, total_points * sizeof(float));

        // 从工作空间获取临时内存（用于存储点到已选点的最小距离）
        float* tmp = static_cast<float*>(workspace);
        PLUGIN_ASSERT(tmp != nullptr);  // 确保工作空间已正确分配

        // 调用CUDA核函数执行最远点采样
        // 核函数参数说明：
        // batch_size: 批处理大小
        // total_points: 总点数量
        // xyz: 点坐标数据
        // offset: 原始点偏移量（指示每个样本的点范围）
        // new_offset: 采样点偏移量（指示每个样本的采样数量）
        // tmp: 临时内存（存储最小距离）
        // idx: 输出采样索引
        // stream: CUDA流
        furthestsampling_cuda_launcher(
            b,
            n_max,
            xyz,
            offset,
            new_offset,
            tmp,
            idx,
            stream
        );

        return STATUS_SUCCESS;
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return -1;
}

// 工作空间大小
size_t FurthestSampling::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    return inputs[0].dims.d[0] * sizeof(float);
}

// 输出数据类型：索引为INT32
DataType FurthestSampling::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    PLUGIN_ASSERT(index == 0 && nbInputs == 3);
    return DataType::kINT32;
}

// 支持的格式：输入float32，输出int32，均为线性格式
bool FurthestSampling::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
{
    //std::cout << "supportsFormatCombination" << std::endl;
    PLUGIN_ASSERT(pos < nbInputs + nbOutputs);

    if (pos == 0)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 1)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 2)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 3)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }

    return false;
}

void FurthestSampling::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
		const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept
{
    //std::cout<<"configurePlugin"<<std::endl;
    try 
    {
        PLUGIN_ASSERT(nbInputs == 3 && nbOutputs == 1); // 确认3个输入和1个输出
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 序列化：仅需保存采样点数
size_t FurthestSampling::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
     return sizeof(int); 
}

void FurthestSampling::serialize(void* buffer) const noexcept 
{
    *static_cast<int*>(buffer) = mSample;
}


// 克隆插件
nvinfer1::IPluginV2DynamicExt* FurthestSampling::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new FurthestSampling(mSample);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void FurthestSampling::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void FurthestSampling::setPluginNamespace(char const* pluginNamespace) noexcept 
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

char const* FurthestSampling::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection FurthestSamplingCreator::mFC{};
std::vector<PluginField> FurthestSamplingCreator::mPluginAttributes;

FurthestSamplingCreator::FurthestSamplingCreator() 
{
    //std::cout<<"FurthestSamplingCreator"<<std::endl;
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr", nullptr, nvinfer1::PluginFieldType::kINT32));
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* FurthestSamplingCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "furthestsampling"; 
}

char const* FurthestSamplingCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* FurthestSamplingCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* FurthestSamplingCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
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
        return new FurthestSampling(sample);
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* FurthestSamplingCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new FurthestSampling(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void FurthestSamplingCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* FurthestSamplingCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}