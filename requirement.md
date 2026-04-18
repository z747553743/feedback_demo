# 整体系统需求
实现一个“用户反馈即代码”的Agentic Pipeline

# 详细功能介绍
Agent可以接受用户在产品上提交的feedback(使用咨询，产品建议、bug)，同时这个Agent也有权限访问产品的代码，希望每当用户有反馈进线的时候，能够对问题进行识别分析打标：1. 如果是产品使用咨询，可直接回复，2. 如果是bug，转为一个bugfix任务；3. 如果是新feature，产出一个需求分析的doc

# 功能底层实现方式
- 通过指定提示词区分不同问题并打标
 - 产品使用咨询场景：直接返回大模型回复信息
 - bugfix任务：使用本地ollama embedding模型 + llama-index实现/code文件夹的项目代码检索。以大模型总结用户反馈的功能问题为输入，检索出相关的代码块，传输到doubao模型做bug分析。完成后记录到bugs_list.jsonl文件中，每一行包含用户ID/提出时间/bug标题/bug详情等信息
 - 新feature：调用子agent产出需求分析的doc

# 开发语言
Python

# 自检清单
程序可运行无报错
