#include "myPlugin.h"
#include <NvInfer.h>
#include <cstring>
#include <vector>
#include <cassert>

using namespace nvinfer1;
using namespace nvinfer1::pluginInternal;
using nvinfer1::plugin::myPlugin;
using nvinfer1::plugin::myPluginCreator;

namespace nvinfer1
{
namespace plugin
{
void myselu_inference(const float* x, const int* a, float* output, int n, cudaStream_t stream);

// 静态类字段的初始化
nvinfer1::PluginFieldCollection myPluginCreator::mfc{};
std::vector<nvinfer1::PluginField> myPluginCreator::mPluginAttributes;

// 用于序列化插件的Helper function
template <typename T>
void writeToBuffer(char*& buffer, const T& val) 
{          
	*reinterpret_cast<T*>(buffer) = val;
	buffer += sizeof(T);
}

// 用于反序列化插件的Helper function
template <typename T>
T readFromBuffer(char const*& buffer) 
{          
	T val = *reinterpret_cast<const T*>(buffer);
	buffer += sizeof(T);
	return val;
}

// 定义插件类MYPlugin
myPlugin::myPlugin(const std::string name, const std::string attr1, float attr3)
	:mLayerName(name), mattr1(attr1), mattr3(attr3)
{
    std::cout<<"myPlugin"<<std::endl;
};

myPlugin::myPlugin(const std::string name, const void* data, size_t length) 
	:mLayerName(name)
{
    std::cout<<"myPlugin()"<<std::endl;       
	// Deserialize in the same order as serialization
	char const* d = static_cast<char const*>(data);
	char const* a = d;
	int nstr = readFromBuffer<int>(d);
	mattr1 = std::string(d, d + nstr);
	d += nstr;
	mattr3 = readFromBuffer<float>(d);
	assert(d == (a + length));
};

char const* myPlugin::getPluginType() const noexcept
{   
	std::cout<<"getPluginType"<<std::endl;         
	return "MYPLUGIN";
}

char const* myPlugin::getPluginVersion() const noexcept
{
 	std::cout<<"getPluginVersion"<<std::endl;             
	return "1";
}

int myPlugin::getNbOutputs() const noexcept 
{
   	std::cout<<"getNbOutputs"<<std::endl;          
	return 1;
}

// 获取该层的输出维度是多少
nvinfer1::DimsExprs myPlugin::getOutputDimensions(int32_t outputIndex,
	const nvinfer1::DimsExprs* inputs, int32_t nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept 
{
    std::cout<<"getOutputDimensions"<<std::endl;         
	//不改变输入尺寸，所以输出尺寸将与输入尺寸相同
	return inputs[0];
}

int myPlugin::initialize() noexcept
{
    std::cout<<"initialize"<<std::endl;          
	return 0;
}

int myPlugin::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
	const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    std::cout<<"enqueue"<<std::endl;   
             
	void* output = outputs[0];
	size_t volume = 1;
	for (int i = 0; i < inputDesc->dims.nbDims; ++i)
	 {            
		volume *= inputDesc->dims.d[i];
	}
	mInputVolume = volume;

	myselu_inference(static_cast<const float*>(inputs[0]),
		static_cast<const int*>(inputs[1]),
		static_cast<float*>(output),
		mInputVolume,
		stream
	);

	return 0;
}

size_t myPlugin::getSerializationSize() const noexcept
{
    std::cout<<"getSerializationSize"<<std::endl;               
	return sizeof(int) + mattr1.size() + sizeof(mattr3);
}

// 该层的参数序列化储存为trtmodel文件
void myPlugin::serialize(void* buffer)  const noexcept
{
    std::cout<<"serialize"<<std::endl;                  
	char* d = static_cast<char*>(buffer);
	char const* a = d;
	int nstr = mattr1.size();
	writeToBuffer(d, nstr);
	memcpy(d, mattr1.data(), nstr);
	d += nstr;
	writeToBuffer(d, mattr3);
	assert(d == a + getSerializationSize());
}

// 判断该插件所支持的数据格式和类型
bool myPlugin::supportsFormatCombination(int32_t pos, const nvinfer1::PluginTensorDesc* inOut, int32_t nbInputs,
	int32_t nbOutputs) noexcept
{
	std::cout<<"supportsFormatCombination"<<std::endl;     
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
    return true;   
}

void myPlugin::terminate() noexcept { }

void myPlugin::destroy() noexcept
{            
	// This gets called when the network containing plugin is destroyed
	delete this;
}

// 配置插件格式:目前这个层所采用的数据格式和类型
void myPlugin::configurePlugin(const  nvinfer1::DynamicPluginTensorDesc* in, int32_t nbInputs,
	const  nvinfer1::DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept
{
    std::cout<<"configurePlugin"<<std::endl;           
    try 
    {
        PLUGIN_ASSERT(nbInputs == 3 && nbOutputs == 1); // 确认3个输入和1个输出
    } 
    catch (std::exception const& e) 
    {
        caughtError(e);
    }
}

// 克隆插件
nvinfer1::IPluginV2DynamicExt* myPlugin::clone() const noexcept
{
    std::cout<<"clone"<<std::endl;      
	auto plugin = new myPlugin(mLayerName, mattr1, mattr3);
	plugin->setPluginNamespace(mNamespace.c_str());
	return plugin;
}

void myPlugin::setPluginNamespace(char const* libNamespace) noexcept
{
    std::cout<<"setPluginNamespace"<<std::endl;                 
	mNamespace = libNamespace;
}

char const* myPlugin::getPluginNamespace() const noexcept
{
    std::cout<<"getPluginNamespace"<<std::endl;               
	return mNamespace.c_str();
}

// 插件创建器
myPluginCreator::myPluginCreator()
{
    std::cout<<"myPluginCreator"<<std::endl;               
	// 描述myPlugin的必要PluginField参数
	mPluginAttributes.emplace_back(nvinfer1::PluginField("attr1", nullptr, nvinfer1::PluginFieldType::kCHAR));
	mPluginAttributes.emplace_back(nvinfer1::PluginField("attr3", nullptr, nvinfer1::PluginFieldType::kFLOAT32));
	// 收集PluginField的参数
	mfc.nbFields = mPluginAttributes.size();
	mfc.fields = mPluginAttributes.data();
}

char const* myPluginCreator::getPluginName() const noexcept
{ 
	std::cout<<"getPluginName"<<std::endl;             
	return "MYPLUGIN";
}

char const* myPluginCreator::getPluginVersion() const noexcept
{
 	std::cout<<"getPluginVersion"<<std::endl;                
	return "1";
}

const nvinfer1::PluginFieldCollection* myPluginCreator::getFieldNames() noexcept
{
 	std::cout<<"getFieldNames"<<std::endl;               
	return &mfc;
}

// 创建plugin
nvinfer1::IPluginV2* myPluginCreator::createPlugin(nvinfer1::AsciiChar const* name,
	nvinfer1::PluginFieldCollection const* fc) noexcept
{
 	std::cout<<"createPlugin"<<std::endl;               
	std::string attr1;
	float attr3;
	const nvinfer1::PluginField* fields = fc->fields;

	// Parse fields from PluginFieldCollection
	for (int i = 0; i < fc->nbFields; ++i)
	 {          
		if (strcmp(fields[i].name, "attr1")==0) 
		{       
			assert(fields[i].type == nvinfer1::PluginFieldType::kCHAR);
			auto cp = static_cast<char const*>(fields[i].data);
			attr1 = std::string(cp, cp + fields[i].length);
		}
		else if (strcmp(fields[i].name, "attr3") == 0) 
		{        
			assert(fields[i].type == nvinfer1::PluginFieldType::kFLOAT32);
			attr3 = *(static_cast<const float*>(fields[i].data));
		}
	}
	return new myPlugin(name, attr1, attr3);
}

// 反序列化插件参数进行创建
nvinfer1::IPluginV2* myPluginCreator::deserializePlugin(nvinfer1::AsciiChar const* name,
	void const* serialData, size_t serialLength)noexcept
{   
	std::cout<<"deserializePlugin"<<std::endl;      
	// This object will be deleted when the network is destroyed, which will
	// call myPlugin::destroy()
	return new myPlugin(name, serialData, serialLength);
}

void myPluginCreator::setPluginNamespace(char const* libNamespace) noexcept
{  
	std::cout<<"setPluginNamespace"<<std::endl;        
	mNamespace = libNamespace;
}

char const* myPluginCreator::getPluginNamespace() const noexcept
{    
	std::cout<<"getPluginNamespace"<<std::endl;      
	return mNamespace.c_str();
}
}
}