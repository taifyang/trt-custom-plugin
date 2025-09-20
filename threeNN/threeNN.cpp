/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "threeNN.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::ThreeNN;
using nvinfer1::plugin::ThreeNNCreator;

// 插件实现
ThreeNN::ThreeNN() 
{

}

ThreeNN::ThreeNN(void const* data, size_t length) 
{

}

ThreeNN::~ThreeNN() {}

// 插件基本信息
char const* ThreeNN::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "three_nn"; 
}

char const* ThreeNN::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int ThreeNN::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 2; 
}

nvinfer1::DimsExprs ThreeNN::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    if(outputIndex == 0)
    {
        nvinfer1::DimsExprs outputDims;
        outputDims.nbDims = 3;
        outputDims.d[0] = exprBuilder.constant(static_cast<int>(inputs[0].d[0]->getConstantValue()));
        outputDims.d[1] = exprBuilder.constant(static_cast<int>(inputs[0].d[1]->getConstantValue()));
        outputDims.d[2] = exprBuilder.constant(static_cast<int>(inputs[0].d[2]->getConstantValue()));
        return outputDims;
    }
    else if(outputIndex == 1)
    {
        nvinfer1::DimsExprs outputDims;
        outputDims.nbDims = 3;
        outputDims.d[0] = exprBuilder.constant(static_cast<int>(inputs[0].d[0]->getConstantValue()));
        outputDims.d[1] = exprBuilder.constant(static_cast<int>(inputs[0].d[1]->getConstantValue()));
        outputDims.d[2] = exprBuilder.constant(static_cast<int>(inputs[0].d[2]->getConstantValue()));
        return outputDims;
    }
}

// 初始化
int ThreeNN::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void ThreeNN::terminate() noexcept {}

// 执行核函数
int ThreeNN::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 3);
        PLUGIN_ASSERT(inputDesc[1].dims.nbDims == 3);  
        PLUGIN_ASSERT(outputDesc[0].dims.nbDims == 3); 
        PLUGIN_ASSERT(outputDesc[1].dims.nbDims == 3); 

        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFLOAT);    
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kFLOAT);    
        PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kFLOAT);  
        PLUGIN_ASSERT(outputDesc[1].type == nvinfer1::DataType::kINT32);

        // 提取输入维度信息 (假设输入维度格式为 [b, n, 3] 和 [b, m, 3])
        const int b = inputDesc[0].dims.d[0];  // batch size
        const int n = inputDesc[0].dims.d[1];  // unknown点数量
        const int m = inputDesc[1].dims.d[1];  // known点数量

        // 验证坐标维度必须为3 (x, y, z)
        PLUGIN_ASSERT(inputDesc[0].dims.d[2] == 3);
        PLUGIN_ASSERT(inputDesc[1].dims.d[2] == 3);

        // 验证输出维度匹配 (输出应为 [b, n, 3]，分别存储3个最近邻的距离平方和索引)
        PLUGIN_ASSERT(outputDesc[0].dims.d[0] == b && outputDesc[0].dims.d[1] == n && outputDesc[0].dims.d[2] == 3);
        PLUGIN_ASSERT(outputDesc[1].dims.d[0] == b && outputDesc[1].dims.d[1] == n && outputDesc[1].dims.d[2] == 3);

        // 转换输入输出指针到对应类型
        const float* unknown = static_cast<const float*>(inputs[0]);  // 输入未知点 [b, n, 3]
        const float* known = static_cast<const float*>(inputs[1]);    // 输入已知点 [b, m, 3]
        float* dist2 = static_cast<float*>(outputs[0]);               // 输出距离平方 [b, n, 3]
        int* idx = static_cast<int*>(outputs[1]);                     // 输出索引 [b, n, 3]

        // 调用核函数包装器执行3NN计算
        three_nn_kernel_wrapper(b, n, m, unknown, known, dist2, idx, stream);

        return STATUS_SUCCESS;
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return -1;
}

// 工作空间大小
size_t ThreeNN::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    return 0;
}

// 输出数据类型：索引为INT32
DataType ThreeNN::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    if(index == 0)  return DataType::kFLOAT;
    else if(index == 1)  return DataType::kINT32;
}

// 支持的格式：输入float32，输出int32，均为线性格式
bool ThreeNN::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
{
    //std::cout << "supportsFormatCombination" << std::endl;
    //return true;

    // 插件有2个输入和2个输出
    PLUGIN_ASSERT(pos < nbInputs + nbOutputs);

    if (pos == 0)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 1)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 2)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 3)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }

    return false;
}

void ThreeNN::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
		const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept
{
    //std::cout<<"configurePlugin"<<std::endl;
    try 
    {
        PLUGIN_ASSERT(nbInputs == 2 && nbOutputs == 2); // 确认2个输入和2个输出
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 序列化：仅需保存采样点数
size_t ThreeNN::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
    return 0; 
}

void ThreeNN::serialize(void* buffer) const noexcept 
{
    //std::cout<<"serialize"<<std::endl;
}


// 克隆插件
nvinfer1::IPluginV2DynamicExt* ThreeNN::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new ThreeNN();
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void ThreeNN::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void ThreeNN::setPluginNamespace(char const* pluginNamespace) noexcept 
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

char const* ThreeNN::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection ThreeNNCreator::mFC{};
std::vector<PluginField> ThreeNNCreator::mPluginAttributes;

ThreeNNCreator::ThreeNNCreator() 
{
    //std::cout<<"ThreeNNCreator"<<std::endl;
    mPluginAttributes.clear();
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* ThreeNNCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "three_nn"; 
}

char const* ThreeNNCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* ThreeNNCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* ThreeNNCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
{
    //std::cout<<"createPlugin"<<std::endl;
    try 
    {
        return new ThreeNN();
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* ThreeNNCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new ThreeNN();
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void ThreeNNCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* ThreeNNCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}