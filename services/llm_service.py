import dashscope
from config import DASHSCOPE_API_KEY

# 初始化千问大模型
dashscope.api_key = DASHSCOPE_API_KEY

def get_qwen_response(prompt: str, system_prompt: str = "你是一个通用信息查询助手，回答要准确、简洁。") -> str:
    """
    调用千问大模型获取通用信息回答
    :param prompt: 用户的问题
    :param system_prompt: 系统提示词，定义助手角色
    :return: 大模型的回答
    """
    try:
        response = dashscope.Generation.call(
            model="qwen-turbo",  # 千问轻量版，也可替换为qwen-plus/qwen-max
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            result_format="message",
            temperature=0.7,  # 回答多样性，0-1之间
            max_tokens=1024    # 最大生成token数
        )
        if response.status_code == 200:
            return response.output.choices[0].message.content
        else:
            return f"大模型调用失败：{response.message}"
    except Exception as e:
        return f"大模型调用异常：{str(e)}"