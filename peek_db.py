import chromadb

# 1. 连接到你之前存储的数据库
client = chromadb.PersistentClient(path="./my_medical_db")

# 2. 获取对应的集合
collection = client.get_collection(name="medical_docs")

# 3. 预览前 10 个存储的知识块
# peek() 方法可以快速查看数据库里的前几条记录
preview_data = collection.peek(limit=10) 

print("🔍 正在从向量数据库中提取知识块预览：")
for i, doc in enumerate(preview_data['documents']):
    print(f"\n--- 知识块 {i+1} ---")
    print(doc)

# 4. 如果你想查看总数，确认一下是不是 1264 个
count = collection.count()
print(f"\n✅ 数据库中当前总共有 {count} 个知识块。")