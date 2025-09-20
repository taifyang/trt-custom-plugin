/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "threeInterpolate.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::ThreeInterpolate;
using nvinfer1::plugin::ThreeInterpolateCreator;

// 插件实现
ThreeInterpolate::ThreeInterpolate()
{
    //std::cout<<"ThreeInterpolate"<<std::endl;
}

ThreeInterpolate::ThreeInterpolate(void const* data, size_t length) 
{

}

ThreeInterpolate::~ThreeInterpolate() {}

// 插件基本信息
char const* ThreeInterpolate::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "three_interpolate"; 
}

char const* ThreeInterpolate::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int ThreeInterpolate::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 1; 
}

nvinfer1::DimsExprs ThreeInterpolate::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    PLUGIN_ASSERT(outputIndex == 0 && nbInputs == 3);
    
    nvinfer1::DimsExprs outputDims;
    outputDims.nbDims = 3;
    
    outputDims.d[0] = exprBuilder.constant(static_cast<int>(inputs[0].d[0]->getConstantValue()));
    outputDims.d[1] = exprBuilder.constant(static_cast<int>(inputs[0].d[1]->getConstantValue()));
    outputDims.d[2] = exprBuilder.constant(static_cast<int>(inputs[1].d[1]->getConstantValue()));
    return outputDims;
}

// 初始化
int ThreeInterpolate::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void ThreeInterpolate::terminate() noexcept {}

// 执行核函数
int ThreeInterpolate::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {
        // 输入维度校验
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 3); 
        PLUGIN_ASSERT(inputDesc[1].dims.nbDims == 3);  
        PLUGIN_ASSERT(inputDesc[2].dims.nbDims == 3);  
        PLUGIN_ASSERT(outputDesc[0].dims.nbDims == 3); 

        // 数据类型校验
        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFLOAT);   
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kINT32);   
        PLUGIN_ASSERT(inputDesc[2].type == nvinfer1::DataType::kFLOAT);    
        PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kFLOAT);  

        // 提取维度信息
        int b = inputDesc[0].dims.d[0];  // 批次大小
        int c = inputDesc[0].dims.d[1];  // 特征通道数
        int m = inputDesc[0].dims.d[2];  // 原始点数量
        int n = inputDesc[1].dims.d[1];  // 插值后点数量

        // 验证维度有效性
        PLUGIN_ASSERT(b > 0 && c > 0 && m > 0 && n > 0);
        PLUGIN_ASSERT(inputDesc[1].dims.d[2] == 3);  // 每个目标点对应3个源点索引
        PLUGIN_ASSERT(inputDesc[2].dims.d[1] == n && inputDesc[2].dims.d[2] == 3);  // weight维度与idx匹配

        // 转换输入输出数据指针
        const float* points = static_cast<const float*>(inputs[0]);  // 源点特征 (B, C, M)
        const int* idx = static_cast<const int*>(inputs[1]);         // 索引 (B, N, 3)
        const float* weight = static_cast<const float*>(inputs[2]);  // 权重 (B, N, 3)
        float* out = static_cast<float*>(outputs[0]);                // 输出特征 (B, C, N)
        
        // 调用CUDA核函数包装器执行插值计算
        three_interpolate_kernel_wrapper(b, c, m, n, points, idx, weight,out, stream);

        return STATUS_SUCCESS;
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return -1;
}

// 工作空间大小
size_t ThreeInterpolate::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    return 0;
}

// 输出数据类型：索引为INT32
DataType ThreeInterpolate::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    PLUGIN_ASSERT(index == 0 && nbInputs == 3);
    return DataType::kFLOAT;
}

// 支持的格式：输入float32，输出int32，均为线性格式
bool ThreeInterpolate::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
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
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 3)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }

    return false;
}

void ThreeInterpolate::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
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
size_t ThreeInterpolate::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
    return 0 ; 
}

void ThreeInterpolate::serialize(void* buffer) const noexcept 
{

}

// 克隆插件
nvinfer1::IPluginV2DynamicExt* ThreeInterpolate::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new ThreeInterpolate();
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void ThreeInterpolate::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void ThreeInterpolate::setPluginNamespace(char const* pluginNamespace) noexcept 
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

char const* ThreeInterpolate::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection ThreeInterpolateCreator::mFC{};
std::vector<PluginField> ThreeInterpolateCreator::mPluginAttributes;

ThreeInterpolateCreator::ThreeInterpolateCreator() 
{
    //std::cout<<"ThreeInterpolateCreator"<<std::endl;
    mPluginAttributes.clear();
    mFC.nbFields = mPluginAttributes.size();
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* ThreeInterpolateCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "three_interpolate"; 
}

char const* ThreeInterpolateCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* ThreeInterpolateCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* ThreeInterpolateCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
{
    //std::cout<<"createPlugin"<<std::endl;
    try 
    {
        return new ThreeInterpolate();
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* ThreeInterpolateCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new ThreeInterpolate();
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void ThreeInterpolateCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* ThreeInterpolateCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}