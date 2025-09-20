/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ballQuery.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::BallQuery;
using nvinfer1::plugin::BallQueryCreator;

// 插件实现
BallQuery::BallQuery(float radis, int sample): mRadis(radis), mSample(sample) 
{
    //std::cout<<"BallQuery"<<std::endl;
}

BallQuery::BallQuery(void const* data, size_t length) 
{
    // 验证序列化数据长度是否匹配预期（float类型半径 + int类型采样点数）
    PLUGIN_ASSERT(length == sizeof(float) + sizeof(int));
    
    // 从序列化数据中解析半径和采样点数
    const char* ptr = static_cast<const char*>(data);
    
    // 读取半径（float类型）
    mRadis = *static_cast<const float*>(static_cast<const void*>(ptr));
    ptr += sizeof(float);
    
    // 读取最大采样点数（int类型）
    mSample = *static_cast<const int*>(static_cast<const void*>(ptr));
    ptr += sizeof(int);
}

BallQuery::~BallQuery() {}

// 插件基本信息
char const* BallQuery::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "ball_query"; 
}

char const* BallQuery::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int BallQuery::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 1; 
}

nvinfer1::DimsExprs BallQuery::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    PLUGIN_ASSERT(outputIndex == 0 && nbInputs == 4);
    
    // 构建输出维度: (B, M)
    nvinfer1::DimsExprs outputDims;
    outputDims.nbDims = 3;
    
    // 第一个维度为批次大小 B (与输入保持一致)
    outputDims.d[0] = exprBuilder.constant(static_cast<int>(inputs[0].d[0]->getConstantValue()));
    outputDims.d[1] = exprBuilder.constant(static_cast<int>(inputs[0].d[1]->getConstantValue()));
    outputDims.d[2] = exprBuilder.constant(mSample);
    return outputDims;
}

// 初始化
int BallQuery::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void BallQuery::terminate() noexcept {}

// 执行核函数
int BallQuery::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {
        // 输入维度校验
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 3);  // new_xyz: (B, M, 3)
        PLUGIN_ASSERT(inputDesc[1].dims.nbDims == 3);  // xyz: (B, N, 3)
        PLUGIN_ASSERT(inputDesc[2].dims.nbDims == 0);  // radius: 标量
        PLUGIN_ASSERT(inputDesc[3].dims.nbDims == 0);  // nsample: 标量
        PLUGIN_ASSERT(outputDesc[0].dims.nbDims == 3); // 输出索引: (B, M, nsample)

        // 数据类型校验
        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFLOAT);    // new_xyz为float
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kFLOAT);    // xyz为float
        PLUGIN_ASSERT(inputDesc[2].type == nvinfer1::DataType::kFLOAT);    // radius为float
        PLUGIN_ASSERT(inputDesc[3].type == nvinfer1::DataType::kINT32);    // nsample为int64
        PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kINT32);   // 输出索引为int32

        // 解析输入参数
        const float* new_xyz = static_cast<const float*>(inputs[0]);  // (B, M, 3)
        const float* xyz = static_cast<const float*>(inputs[1]);      // (B, N, 3)
        int* idx = static_cast<int*>(outputs[0]);                     // 输出索引矩阵 (B, M, nsample)

        // 解析维度信息
        int b = inputDesc[0].dims.d[0];  // 批次大小
        int m = inputDesc[0].dims.d[1];  // 采样点数量 (new_xyz的点数)
        int n = inputDesc[1].dims.d[1];  // 原始点数量 (xyz的点数)

        // const float* inputs2 = static_cast<const float*>(inputs[2]);
        // float* h_inputs2 = new float;
        // cudaMemcpy(h_inputs2, inputs2, sizeof(float), cudaMemcpyDeviceToHost);
        // mRadis = h_inputs2[0];

        // const int* inputs3 = static_cast<const int*>(inputs[3]);
        // int* h_inputs3 = new int;
        // cudaMemcpy(h_inputs3, inputs3, sizeof(int), cudaMemcpyDeviceToHost);
        // mSample = h_inputs3[0];
        //std::cout << "radius: " << mRadis << " sample: " << mSample << std::endl;

        // 调用球查询核函数包装器
        query_ball_point_kernel_wrapper(
            b,          // 批次大小
            n,          // 原始点数量
            m,          // 采样点数量
            mRadis,     // 查询半径
            mSample,    // 最大采样点数
            new_xyz,    // 采样点坐标 (B, M, 3)
            xyz,        // 原始点坐标 (B, N, 3)
            idx,        // 输出索引 (B, M, nsample)
            stream      // CUDA流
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
size_t BallQuery::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    PLUGIN_ASSERT(nbInputs == 4 && nbOutputs == 1);
    
    // 解析输入维度: new_xyz (B, M, 3), xyz (B, N, 3)
    int B = inputs[0].dims.d[0];  // 批次大小
    int M = inputs[0].dims.d[1];  // 采样点数量
    int N = inputs[1].dims.d[1];  // 原始点数量

    // 工作空间用途：存储每个查询点的临时候选索引（假设最多可能需要N个候选点）
    // 每个索引为int32类型，按最大可能需求分配
    size_t tempIndicesSize = B * M * N * sizeof(int32_t);
    
    // 额外预留一些空间用于其他临时变量（如距离计算缓冲区）
    size_t extraSpace = B * M * N * sizeof(float);  // 存储距离的float缓冲区
    
    return tempIndicesSize + extraSpace;
}

// 输出数据类型：索引为INT32
DataType BallQuery::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    PLUGIN_ASSERT(index == 0 && nbInputs == 4);
    return DataType::kINT32;
}

// 支持的格式：输入float32，输出int32，均为线性格式
bool BallQuery::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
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
    return false;
}

void BallQuery::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
		const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept
{
    //std::cout<<"configurePlugin"<<std::endl;
    try 
    {
        PLUGIN_ASSERT(nbInputs == 4 && nbOutputs == 1); // 确认2个输入和1个输出
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 序列化：仅需保存采样点数
size_t BallQuery::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
    return sizeof(float) + sizeof(int) ; 
}

void BallQuery::serialize(void* buffer) const noexcept 
{
    //std::cout << "serialize" << std::endl;
    // 序列化半径和采样点数
    char* ptr = static_cast<char*>(buffer);
    // 保存半径(mRadis)
    *static_cast<float*>(static_cast<void*>(ptr)) = mRadis;
    ptr += sizeof(float);
    // 保存最大采样点数(mSample)
    *static_cast<int*>(static_cast<void*>(ptr)) = mSample;
    ptr += sizeof(int);
}

// 克隆插件
nvinfer1::IPluginV2DynamicExt* BallQuery::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new BallQuery(mRadis, mSample);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void BallQuery::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void BallQuery::setPluginNamespace(char const* pluginNamespace) noexcept 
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

char const* BallQuery::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection BallQueryCreator::mFC{};
std::vector<PluginField> BallQueryCreator::mPluginAttributes;

BallQueryCreator::BallQueryCreator() 
{
    //std::cout<<"BallQueryCreator"<<std::endl;
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr1", nullptr, nvinfer1::PluginFieldType::kFLOAT32));
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr2", nullptr, nvinfer1::PluginFieldType::kINT32));
    mFC.nbFields = mPluginAttributes.size();
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* BallQueryCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "ball_query"; 
}

char const* BallQueryCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* BallQueryCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* BallQueryCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
{
    //std::cout<<"createPlugin"<<std::endl;
    try 
    {
        float radius = 0.0f;
        int sample = 0;  
        for (int i = 0; i < fc->nbFields; ++i) {
            const PluginField& field = fc->fields[i];
            if (strcmp(field.name, "attr1") == 0) {
                if (field.type == PluginFieldType::kFLOAT32) {
                    radius = *static_cast<const float*>(field.data);
                }
            }
            if (strcmp(field.name, "attr2") == 0) {
                if (field.type == PluginFieldType::kINT32) {
                    sample = *static_cast<const int*>(field.data);
                }
            }
        }
        //std::cout<<"radius: "<<radius<<" sample: "<<sample<<std::endl;
        return new BallQuery(radius, sample);
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* BallQueryCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new BallQuery(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void BallQueryCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* BallQueryCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}