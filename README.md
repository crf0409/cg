# cg | LLM 推理管道（vLLM + 嵌入 + OSS）

面向生产环境的大语言模型推理与嵌入生成管道，集成 vLLM 加速推理、向量嵌入生成和对象存储（OSS）上传。

## 功能特性

- vLLM 高并发推理服务封装
- 文本向量嵌入生成（支持批量）
- OSS（阿里云 / MinIO）文件上传与管理
- 结构化输出解析（JSON / Markdown）

## 快速开始

```bash
pip install -r requirements.txt

# 启动 vLLM 推理服务（参考 vllm启动 文件中的命令）

# 生成嵌入
python model_and_embedding.py --input data.txt

# 调用模型 API
python ask_oss.py --query "你的问题"
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `ask_oss.py` | 模型问答 + OSS 结果上传 |
| `model_and_embedding.py` | 嵌入模型封装 |
| `ord.py` | 有序输出处理 |
| `t2w.py` | 文本转 Word 文档 |
| `vllm启动` | vLLM 服务启动命令参考 |
