/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "knnQuery.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::knnQuery;
using nvinfer1::plugin::knnQueryCreator;

// 插件实现
knnQuery::knnQuery(int sample) : mSample(sample)
{
    //std::cout<<"knnQuery"<<std::endl;
}

knnQuery::knnQuery(void const* data, size_t length) 
{
    mSample = *static_cast<int const*>(data);
}

knnQuery::~knnQuery() {}

// 插件基本信息
char const* knnQuery::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "knnquery"; 
}

char const* knnQuery::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int knnQuery::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 2; 
}

nvinfer1::DimsExprs knnQuery::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    PLUGIN_ASSERT(nbInputs == 5);
    
    // 构建输出维度: (B, M)
    nvinfer1::DimsExprs outputDims;
    outputDims.nbDims = 2;
    
    // 第一个维度为批次大小 B (与输入保持一致)
    outputDims.d[0] = exprBuilder.constant(static_cast<int>(inputs[2].d[0]->getConstantValue()));
    outputDims.d[1] = exprBuilder.constant(mSample);
    return outputDims;
}

// 初始化
int knnQuery::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void knnQuery::terminate() noexcept {}

// 执行核函数
int knnQuery::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {       
        // 验证输入维度
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 0);       // nsample (标量)
        PLUGIN_ASSERT(inputDesc[1].dims.nbDims == 2);       // xyz: (总点数, 3)
        PLUGIN_ASSERT(inputDesc[2].dims.nbDims == 2);       // new_xyz: (总查询点, 3)
        PLUGIN_ASSERT(inputDesc[3].dims.nbDims == 1);       // offset: 原始点云批次偏移
        PLUGIN_ASSERT(inputDesc[4].dims.nbDims == 1);       // new_offset:  查询点批次偏移
        PLUGIN_ASSERT(inputDesc[1].dims.d[1] == 3);         // xyz为3D点
        PLUGIN_ASSERT(inputDesc[2].dims.d[1] == 3);         // new_xyz为3D点

        // 验证数据类型
        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kINT32);   // nsample类型
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kFLOAT);   // xyz类型
        PLUGIN_ASSERT(inputDesc[2].type == nvinfer1::DataType::kFLOAT);   // new_xyz类型
        PLUGIN_ASSERT(inputDesc[3].type == nvinfer1::DataType::kINT32);   // offset类型
        PLUGIN_ASSERT(inputDesc[4].type == nvinfer1::DataType::kINT32);   // new_offset类型
        PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kINT32);  // 输出索引类型
        PLUGIN_ASSERT(outputDesc[1].type == nvinfer1::DataType::kFLOAT);  // 输出索引类型

        // 绑定输入数据指针
        const float* xyz = static_cast<const float*>(inputs[1]);
        const float* newXyz;
        if(inputs[2] == nullptr)
            newXyz = xyz;
        else
            newXyz = static_cast<const float*>(inputs[2]);
        const int* offset = static_cast<const int*>(inputs[3]);
        const int* newOffset = static_cast<const int*>(inputs[4]);
        int m = inputDesc[2].dims.d[0];
        //std::cout<<"--------------"<<mSample<<std::endl;

        // 绑定输出数据指针
        int* idx = static_cast<int*>(outputs[0]);       // 近邻索引输出: (m, nsample)
        float* dist2 = static_cast<float*>(outputs[1]); // 近邻距离平方输出: (m, nsample)
        cudaMemset(idx, 0, m * mSample * sizeof(int));
        cudaMemset(dist2, 0, m * mSample * sizeof(float));

        // 调用CUDA核函数执行KNN查询
        knnquery_cuda_launcher(
            m,              // 总查询点数量
            mSample,        // 近邻数量k
            xyz,            // 原始点云数据
            newXyz,         // 查询点数据
            offset,         // 原始点云批次偏移
            newOffset,      // 查询点批次偏移
            idx,            // 输出索引
            dist2,          // 输出距离平方
            stream          // CUDA流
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
size_t knnQuery::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    return 0;
}

// 输出数据类型：索引为INT32
DataType knnQuery::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    PLUGIN_ASSERT(nbInputs == 5);
    if(index==0)    return DataType::kINT32;
    if(index==1)    return DataType::kFLOAT;
}


bool knnQuery::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
{
    //std::cout << "supportsFormatCombination" << std::endl;

    PLUGIN_ASSERT(pos < nbInputs + nbOutputs);

    if (pos == 0)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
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
    else if (pos == 4)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 5)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 6)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }

    return false;
}

void knnQuery::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
		const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept
{
    //std::cout<<"configurePlugin"<<std::endl;
    try 
    {
        PLUGIN_ASSERT(nbInputs == 5 && nbOutputs == 2); 
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 序列化：仅需保存采样点数
size_t knnQuery::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
    return sizeof(int); 
}

void knnQuery::serialize(void* buffer) const noexcept 
{
    //std::cout<<"serialize"<<std::endl;
    //memcpy(buffer, &mNumSamples, sizeof(int));  // 此处参数为void*，与修正后的头文件匹配
    *static_cast<int*>(buffer) = mSample;
}


// 克隆插件
nvinfer1::IPluginV2DynamicExt* knnQuery::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new knnQuery(mSample);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void knnQuery::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void knnQuery::setPluginNamespace(char const* pluginNamespace) noexcept 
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

char const* knnQuery::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection knnQueryCreator::mFC{};
std::vector<PluginField> knnQueryCreator::mPluginAttributes;

knnQueryCreator::knnQueryCreator() 
{
    //std::cout<<"knnQueryCreator"<<std::endl;
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr", nullptr, nvinfer1::PluginFieldType::kINT32));
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* knnQueryCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "knnquery"; 
}

char const* knnQueryCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* knnQueryCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* knnQueryCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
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
        return new knnQuery(sample);
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* knnQueryCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new knnQuery(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void knnQueryCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* knnQueryCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}