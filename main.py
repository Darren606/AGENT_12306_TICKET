# 导入必要的库
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import asyncio
import threading
import os
import sys
import re
from dotenv import load_dotenv
import dashscope

# ====================== 1. 解决Windows编码问题（核心） ======================
if sys.platform == "win32":
    import io
    # 强制设置标准输出/错误为UTF-8编码，解决gbk编码错误
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ====================== 2. 加载环境变量与配置 ======================
# 加载.env文件
load_dotenv(dotenv_path=".env", override=True)

# 配置千问大模型API Key（阿里云DashScope）
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY or DASHSCOPE_API_KEY.strip() == "":
    raise ValueError("请在.env文件中配置有效的DASHSCOPE_API_KEY（从阿里云DashScope获取）")
dashscope.api_key = DASHSCOPE_API_KEY

# ====================== 3. 工具函数（字符过滤+意图识别） ======================
def filter_special_chars(text: str) -> str:
    """过滤无法被gbk编码的特殊Unicode字符，消除编码警告"""
    # 修正正则转义警告：使用\\s替代\s
    pattern = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：""''()（）【】\\s]')
    return pattern.sub('', text)

def is_train_query(question: str) -> bool:
    """判断用户问题是否为火车票查询（关键词匹配）"""
    train_keywords = ["车票", "火车票", "高铁", "动车", "车次", "12306", "订票", "出发", "到达", "南昌", "上海", "广州", "北京"]
    return any(keyword in question for keyword in question)

# ====================== 4. 定义模型与FastAPI应用 ======================
app = FastAPI(title="AI Agent 信息查询服务", version="1.0")

# 请求模型：用户的问题+查询类型
class QueryRequest(BaseModel):
    question: str  # 用户输入的问题
    query_type: str = "auto"  # auto:自动识别, train:火车票, general:通用信息

# 响应模型：标准化返回格式
class QueryResponse(BaseModel):
    code: int  # 200成功，400参数错误，500服务器错误
    message: str  # 提示信息
    data: str  # 核心回答内容

# ====================== 5. 核心业务逻辑（千问大模型处理所有查询） ======================
async def get_ai_response(question: str, is_train: bool = False) -> str:
    """调用千问大模型，根据是否为火车票查询调整提示词"""
    try:
        # 针对火车票查询的专属提示词，让回答更精准
        if is_train:
            system_prompt = """你是一个专业的火车票查询助手，能够回答用户关于火车票、高铁、动车的车次、时间、票价、余票等问题。
            如果用户的问题中包含出发地、目的地和日期，请尽可能详细地提供相关信息；如果信息不全，请提示用户补充。
            回答要简洁、准确，避免使用特殊符号。"""
        else:
            system_prompt = """你是一个智能通用信息查询助手，能够回答用户的各类通用问题。
            回答要准确、简洁、友好，避免使用特殊符号。"""
        
        # 调用千问大模型（同步调用，避免asyncio的底层异常）
        response = dashscope.Generation.call(
            model="qwen-turbo",  # 千问轻量版，稳定且响应快
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0.7,  # 回答多样性
            max_tokens=1024,  # 最大生成字符数
            result_format="message"  # 易解析的返回格式
        )

        # 处理返回结果
        if response.status_code == 200:
            result = response.output.choices[0].message.content
            return filter_special_chars(result)
        else:
            error_msg = f"大模型调用失败：{response.message}"
            return filter_special_chars(error_msg)
    except Exception as e:
        error_msg = f"查询失败：{str(e)}"
        return filter_special_chars(error_msg)

async def query_logic(request: QueryRequest) -> QueryResponse:
    """统一处理Web接口和命令行的查询请求"""
    try:
        # 校验用户输入是否为空
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="问题不能为空，请输入有效的查询内容")
        
        question = request.question.strip()
        # 判断查询类型
        if request.query_type == "auto":
            is_train = is_train_query(question)
            result = await get_ai_response(question, is_train)
        elif request.query_type == "train":
            result = await get_ai_response(question, is_train=True)
        elif request.query_type == "general":
            result = await get_ai_response(question, is_train=False)
        else:
            raise HTTPException(status_code=400, detail="查询类型仅支持auto/train/general")
        
        return QueryResponse(code=200, message="查询成功", data=result)
    # 处理已知的HTTP异常（参数错误）
    except HTTPException as e:
        return QueryResponse(code=e.status_code, message=e.detail, data="")
    # 处理未知的服务器异常
    except Exception as e:
        error_msg = filter_special_chars(str(e))
        return QueryResponse(code=500, message=f"服务器内部错误：{error_msg}", data="")

# ====================== 6. FastAPI接口定义 ======================
@app.post("/api/query", response_model=QueryResponse, summary="信息查询接口")
async def api_query(request: QueryRequest):
    """Web API接口：接收查询请求，返回AI回答"""
    return await query_logic(request)

@app.get("/health", summary="健康检查接口")
def health_check():
    """健康检查接口：AGENT BAY部署时必备，用于检测服务是否正常"""
    return {"status": "ok", "message": "AI Agent服务运行正常"}

# ====================== 7. 命令行交互逻辑（用户友好） ======================
async def cli_interaction():
    """命令行交互：用户输入问题，AI返回回答"""
    print("="*50)
    print("AI Agent服务已启动，输入内容即可交互（输入'exit'退出）")
    print("支持查询：火车票信息（如：今天南昌到上海的高铁）、通用信息（如：南昌的天气）")
    print("="*50)
    while True:
        try:
            user_input = input("你：")
            # 处理空输入
            if not user_input.strip():
                print("Agent：请输入有效的问题！")
                continue
            # 退出指令
            if user_input.lower() == "exit":
                print("Agent：再见！")
                break
            # 调用核心逻辑获取回答
            request = QueryRequest(question=user_input, query_type="auto")
            response = await query_logic(request)
            print(f"Agent：{response.data}")
        # 捕获交互中的所有异常，避免程序崩溃
        except Exception as e:
            error_msg = filter_special_chars(str(e))
            print(f"Agent：出错了：{error_msg}")

# ====================== 8. 服务启动逻辑（Web服务+命令行交互） ======================
def run_uvicorn():
    """启动Uvicorn Web服务（在子线程中运行）"""
    # 日志级别设为error，减少无关日志干扰
    uvicorn.run(app, host=HOST, port=PORT, log_level="error")

if __name__ == "__main__":
    # 配置服务地址和端口
    HOST = "0.0.0.0"
    PORT = 8000

    # 启动Web服务线程（守护线程，随主线程退出）
    web_thread = threading.Thread(target=run_uvicorn, daemon=True)
    web_thread.start()
    print(f"Web服务已启动：http://{HOST}:{PORT}（日志级别：error）")

    # 启动命令行交互（主线程）
    asyncio.run(cli_interaction())