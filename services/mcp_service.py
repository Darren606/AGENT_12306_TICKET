from ms_agent import LLMAgent
from config import MCP_CONFIG
import asyncio

# 全局初始化LLMAgent（只初始化一次，提升性能）
agent = LLMAgent(mcp_config=MCP_CONFIG)

async def get_12306_info(question: str) -> str:
    """
    调用12306-MCP获取火车票信息
    :param question: 用户的火车票查询问题（如"查询北京到上海的高铁"）
    :return: 火车票查询结果
    """
    try:
        result = await agent.run(question)
        return result
    except Exception as e:
        return f"火车票查询失败：{str(e)}"

# 同步调用封装（兼容同步场景）
def get_12306_info_sync(question: str) -> str:
    return asyncio.run(get_12306_info(question))