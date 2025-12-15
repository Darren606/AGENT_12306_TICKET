# test_mcp.py
from ms_agent import LLMAgent
import asyncio

# 你的12306-MCP配置
mcp_config = {
  "mcpServers": {
    "12306-mcp": {
      "type": "streamable_http",
      "url": "https://mcp.api-inference.modelscope.net/a94fd5687fda47/mcp"
    }
  }
}

# 异步测试MCP调用
async def test_mcp():
    agent = LLMAgent(mcp_config=mcp_config)
    try:
        # 明确的火车票查询问题
        question = "查询2025年12月15日广州到北京的高铁车次信息"
        result = await agent.run(question)
        print("MCP返回结果：", result)
    except Exception as e:
        print("MCP调用失败：", str(e))

if __name__ == "__main__":
    asyncio.run(test_mcp())