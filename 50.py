import os
from openai import OpenAI
from dotenv import load_dotenv

# 加载环境变量（从 .env 文件读取 API Key，避免硬编码）
load_dotenv()


class DeepSeekChatbot:
    def __init__(self):
        """初始化 DeepSeek 客户端"""
        # 从环境变量获取 API Key（若未配置则抛出异常）
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("请配置 DEEPSEEK_API_KEY 环境变量！")

        # 初始化 OpenAI 兼容客户端（指定 DeepSeek 接口地址）
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com/v1"  # DeepSeek 官方兼容接口
        )
        # 指定使用的模型（DeepSeek 主流模型，可替换为 deepseek-chat-32k 等）
        self.model = "deepseek-chat"

    def chat(self, user_question: str) -> str:
        """
        调用 DeepSeek 模型回答用户问题
        :param user_question: 用户输入的文本问题
        :return: 模型的回复文本
        """
        try:
            # 调用模型接口
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    # 系统提示词（可自定义，引导模型行为）
                    {"role": "system", "content": "你是一个友好的助手，回答简洁、准确、易懂。"},
                    # 用户输入的问题
                    {"role": "user", "content": user_question}
                ],
                temperature=0.7,  # 回复随机性（0-1，值越高越灵活）
                stream=False  # 非流式输出（直接获取完整回复）
            )
            # 提取并返回模型回复
            return completion.choices[0].message.content.strip()

        except Exception as e:
            # 异常处理（打印错误信息）
            return f"调用模型失败：{str(e)}"


def main():
    """主函数：交互式聊天"""
    print("=== DeepSeek 简易 Chatbot ===")
    print("输入 'exit' 或 'quit' 退出聊天\n")

    # 初始化 Chatbot
    try:
        chatbot = DeepSeekChatbot()
    except ValueError as e:
        print(f"初始化失败：{e}")
        return

    # 循环接收用户输入
    while True:
        user_input = input("你：").strip()
        # 退出条件
        if user_input.lower() in ["exit", "quit"]:
            print("Chatbot：再见！")
            break
        # 空输入处理
        if not user_input:
            print("Chatbot：请输入有效问题！")
            continue
        # 调用模型并打印回复
        response = chatbot.chat(user_input)
        print(f"Chatbot：{response}\n")


if __name__ == "__main__":
    main()