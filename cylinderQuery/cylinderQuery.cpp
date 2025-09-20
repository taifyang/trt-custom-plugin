/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cylinderQuery.h"
#include "common/dimsHelpers.h"

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::CylinderQuery;
using nvinfer1::plugin::CylinderQueryCreator;

// 插件实现
CylinderQuery::CylinderQuery(float radis, float hmin, float hmax, int sample): 
mRadis(radis), mHmin(hmin), mHmax(hmax), mSample(sample) 
{
    //std::cout<<"CylinderQuery"<<std::endl;
}

CylinderQuery::CylinderQuery(void const* data, size_t length) 
{
    // 验证序列化数据长度是否匹配预期（float类型半径 + int类型采样点数）
    PLUGIN_ASSERT(length == 3 * sizeof(float) + sizeof(int));
    
    // 从序列化数据中解析半径和采样点数
    const char* ptr = static_cast<const char*>(data);
    
    mRadis = *static_cast<const float*>(static_cast<const void*>(ptr));
    ptr += sizeof(float);

    mHmin = *static_cast<const float*>(static_cast<const void*>(ptr));
    ptr += sizeof(float);

    mHmax = *static_cast<const float*>(static_cast<const void*>(ptr));
    ptr += sizeof(float);
    
    mSample = *static_cast<const int*>(static_cast<const void*>(ptr));
    ptr += sizeof(int);
}

CylinderQuery::~CylinderQuery() {}

// 插件基本信息
char const* CylinderQuery::getPluginType() const noexcept 
{ 
    //std::cout<<"getPluginType"<<std::endl;
    return "cylinder_query"; 
}

char const* CylinderQuery::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

int CylinderQuery::getNbOutputs() const noexcept 
{ 
    //std::cout<<"getNbOutputs"<<std::endl;
    return 1; 
}

nvinfer1::DimsExprs CylinderQuery::getOutputDimensions(int outputIndex,
	const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    //std::cout << "getOutputDimensions" << std::endl;
    // 验证输出索引和输入数量
    PLUGIN_ASSERT(outputIndex == 0 && nbInputs == 7);
    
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
int CylinderQuery::initialize() noexcept 
{ 
    return STATUS_SUCCESS; 
}

// 销毁资源
void CylinderQuery::terminate() noexcept {}

// 执行核函数
int CylinderQuery::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    //std::cout << "enqueue" << std::endl;
    try 
    {
        // 输入维度校验
        PLUGIN_ASSERT(inputDesc[0].dims.nbDims == 3);  
        PLUGIN_ASSERT(inputDesc[1].dims.nbDims == 3);  
        PLUGIN_ASSERT(inputDesc[2].dims.nbDims == 3);  
        PLUGIN_ASSERT(inputDesc[3].dims.nbDims == 0);  
        PLUGIN_ASSERT(inputDesc[4].dims.nbDims == 0);
        PLUGIN_ASSERT(inputDesc[5].dims.nbDims == 0);
        PLUGIN_ASSERT(inputDesc[6].dims.nbDims == 0); 
        PLUGIN_ASSERT(outputDesc[0].dims.nbDims == 3); 

        // 数据类型校验
        PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFLOAT);    
        PLUGIN_ASSERT(inputDesc[1].type == nvinfer1::DataType::kFLOAT);    
        PLUGIN_ASSERT(inputDesc[2].type == nvinfer1::DataType::kFLOAT);   
        PLUGIN_ASSERT(inputDesc[3].type == nvinfer1::DataType::kFLOAT);  
        PLUGIN_ASSERT(inputDesc[4].type == nvinfer1::DataType::kFLOAT);
        PLUGIN_ASSERT(inputDesc[5].type == nvinfer1::DataType::kFLOAT);
        PLUGIN_ASSERT(inputDesc[6].type == nvinfer1::DataType::kINT32); //kINT64
        PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kINT32);  

        // 解析输入维度参数
        int b = inputDesc[0].dims.d[0];  // 批次大小 (B)
        int m = inputDesc[0].dims.d[1];  // 查询点数量 (M)
        int n = inputDesc[1].dims.d[1];  // 原始点云数量 (N)

        // 调用核函数包装器执行圆柱查询
        query_cylinder_point_kernel_wrapper(
            b,                  // 批次大小
            n,                  // 原始点数量
            m,                  // 查询点数量
            mRadis,             // 圆柱半径
            mHmin,              // 圆柱高度下限
            mHmax,              // 圆柱高度上限
            mSample,            // 采样点数
            static_cast<const float*>(inputs[0]),  // 查询点坐标 (new_xyz)
            static_cast<const float*>(inputs[1]),  // 原始点坐标 (xyz)
            static_cast<const float*>(inputs[2]),  // 旋转信息 (rot)
            static_cast<int*>(outputs[0]),         // 输出索引结果 (idx)
            stream              // CUDA流
        );
        

// query_cylinder_point_kernel_wrapper(int b, int n, int m, float radius, float hmin, float hmax,
//                                      int nsample, const float *new_xyz,
//                                      const float *xyz, const float *rot, int *idx, cudaStream_t stream);

        return STATUS_SUCCESS;
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return -1;
}

// 工作空间大小
size_t CylinderQuery::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
		int nbInputs, const nvinfer1::PluginTensorDesc* outputs,
		int nbOutputs) const noexcept 
{ 
    try 
    {
        // 输入数量和维度校验
        PLUGIN_ASSERT(nbInputs == 7);  // 确认输入数量为7（与插件设计一致）
        PLUGIN_ASSERT(inputs[0].dims.nbDims == 3);  // 查询点坐标维度 (B, M, 3)
        PLUGIN_ASSERT(inputs[1].dims.nbDims == 3);  // 原始点坐标维度 (B, N, 3)

        // 解析关键维度：批次大小B、查询点数量M
        int b = inputs[0].dims.d[0];  // 批次大小
        int m = inputs[0].dims.d[1];  // 每个批次的查询点数量

        // 工作空间用途：存储每个查询点的候选点临时索引（或中间计算结果）
        // 此处假设每个查询点需要一个int类型的临时缓存（例如存储候选点数量）
        // 可根据实际核函数需求调整计算方式（如增加维度或类型）
        size_t workspaceSize = b * m * sizeof(int);

        return workspaceSize;
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return 0;
}

// 输出数据类型：索引为INT32
DataType CylinderQuery::getOutputDataType(int index, DataType const* inputTypes, int nbInputs) const noexcept 
{
    //std::cout<<"getOutputDataType"<<std::endl;  
    PLUGIN_ASSERT(index == 0 && nbInputs == 7);
    return DataType::kINT32;
}

// 支持的格式：输入float32，输出int32，均为线性格式
bool CylinderQuery::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept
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
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 4)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 5)
    {
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 6)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) //kINT64
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    else if (pos == 7)
    {
        return (inOut[pos].type == nvinfer1::DataType::kINT32) 
            && (inOut[pos].format == nvinfer1::PluginFormat::kLINEAR);
    }
    return false;
}

void CylinderQuery::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
		const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept
{
    //std::cout<<"configurePlugin"<<std::endl;
    try 
    {
        PLUGIN_ASSERT(nbInputs == 7 && nbOutputs == 1); // 确认2个输入和1个输出
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 序列化：仅需保存采样点数
size_t CylinderQuery::getSerializationSize() const noexcept 
{ 
    //std::cout<<"getSerializationSize"<<std::endl;
    return 3 * sizeof(float) + sizeof(int) ; 
}

void CylinderQuery::serialize(void* buffer) const noexcept 
{
    //std::cout << "serialize" << std::endl;
    char* ptr = static_cast<char*>(buffer);

    *static_cast<float*>(static_cast<void*>(ptr)) = mRadis;
    ptr += sizeof(float);

    *static_cast<float*>(static_cast<void*>(ptr)) = mHmin;
    ptr += sizeof(float);
    
    *static_cast<float*>(static_cast<void*>(ptr)) = mHmax;
    ptr += sizeof(float);

    *static_cast<int*>(static_cast<void*>(ptr)) = mSample;
    ptr += sizeof(int);
}

// 克隆插件
nvinfer1::IPluginV2DynamicExt* CylinderQuery::clone() const noexcept 
{
    //std::cout<<"clone"<<std::endl;
    try
    {
        return new CylinderQuery(mRadis, mHmin, mHmax, mSample);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void CylinderQuery::destroy() noexcept 
{ 
    delete this; 
}

// 命名空间管理
void CylinderQuery::setPluginNamespace(char const* pluginNamespace) noexcept 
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

char const* CylinderQuery::getPluginNamespace() const noexcept 
{ 
    //std::cout<<"getPluginNamespace"<<std::endl;
    return mPluginNamespace.c_str(); 
}

// 插件创建器实现
PluginFieldCollection CylinderQueryCreator::mFC{};
std::vector<PluginField> CylinderQueryCreator::mPluginAttributes;

CylinderQueryCreator::CylinderQueryCreator() 
{
    //std::cout<<"CylinderQueryCreator"<<std::endl;
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr1", nullptr, nvinfer1::PluginFieldType::kFLOAT32));
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr2", nullptr, nvinfer1::PluginFieldType::kFLOAT32));
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr3", nullptr, nvinfer1::PluginFieldType::kFLOAT32));
    mPluginAttributes.emplace_back(nvinfer1::PluginField("attr4", nullptr, nvinfer1::PluginFieldType::kINT32));
    mFC.nbFields = mPluginAttributes.size();
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* CylinderQueryCreator::getPluginName() const noexcept 
{ 
    //std::cout<<"getPluginName"<<std::endl;
    return "cylinder_query"; 
}

char const* CylinderQueryCreator::getPluginVersion() const noexcept 
{ 
    //std::cout<<"getPluginVersion"<<std::endl;
    return "1"; 
}

PluginFieldCollection const* CylinderQueryCreator::getFieldNames() noexcept 
{ 
    //std::cout<<"getFieldNames"<<std::endl;
    return &mFC; 
}

IPluginV2* CylinderQueryCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept 
{
    //std::cout<<"createPlugin"<<std::endl;
    try 
    {
        float radius = 0.0f;
        float hmin = 0.0f;
        float hmax = 0.0f;
        int sample = 0;  
        for (int i = 0; i < fc->nbFields; ++i) {
            const PluginField& field = fc->fields[i];
            if (strcmp(field.name, "attr1") == 0) {
                if (field.type == PluginFieldType::kFLOAT32) {
                    radius = *static_cast<const float*>(field.data);
                }
            }
            if (strcmp(field.name, "attr2") == 0) {
                if (field.type == PluginFieldType::kFLOAT32) {
                    hmin = *static_cast<const float*>(field.data);
                }
            }
            if (strcmp(field.name, "attr3") == 0) {
                if (field.type == PluginFieldType::kFLOAT32) {
                    hmax = *static_cast<const float*>(field.data);
                }
            }
            if (strcmp(field.name, "attr4") == 0) {
                if (field.type == PluginFieldType::kINT32) {
                    sample = *static_cast<const int*>(field.data);
                }
            }
        }
        //std::cout<<"radius: "<<radius<<" sample: "<<sample<<std::endl;
        return new CylinderQuery(radius, hmin, hmax, sample);
    }
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* CylinderQueryCreator::deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept 
{
    //std::cout<<"deserializePlugin"<<std::endl;
    try
    {
        // This object will be deleted when the network is destroyed, which will
        // call Concat::destroy()
        IPluginV2Ext* plugin = new CylinderQuery(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void CylinderQueryCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	//std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* CylinderQueryCreator::getPluginNamespace() const noexcept
{    
	//std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}