
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import os,json,csv,math,sqlite3,re,operator

folder=Path(__file__).resolve().parent
load_dotenv(folder/".env")
key=os.getenv("OPENAI_API_KEY")
if not key:
    raise SystemExit("Не знайдено API-ключ")
client=OpenAI(api_key=key)
model="gpt-4o-mini"
emb_model="text-embedding-3-small"

def clean(value):
    value=value.replace(chr(42),"").replace(chr(35),"")
    value=re.sub(r"(?m)^\s*[-•]\s+","",value)
    return value.strip()

def ask(prompt):
    response=client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":"Відповідай українською звичайним текстом без Markdown. Якщо інформації немає в контексті, прямо повідом про це."},
            {"role":"user","content":prompt}
        ],
        temperature=0
    )
    return clean(response.choices[0].message.content or "")

def embed(value):
    return client.embeddings.create(
        model=emb_model,input=value
    ).data[0].embedding

def similarity(a,b):
    dot=sum(map(operator.mul,a,b))
    na=math.sqrt(sum(map(operator.mul,a,a)))
    nb=math.sqrt(sum(map(operator.mul,b,b)))
    return dot/(na*nb) if na and nb else 0

documents={
    "strength.txt":(
        "Силові тренування розвивають м'язову силу. "
        "Приклади: присідання, випади, віджимання, підтягування, "
        "жим гантелей. Початківцям важливо вивчити правильну "
        "техніку та поступово збільшувати навантаження. "
        "Між важкими тренуваннями потрібен відпочинок."
    ),
    "cardio.txt":(
        "Кардіотренування покращують витривалість. "
        "До них належать біг, швидка ходьба, плавання, "
        "велосипед, танці та скакалка. "
        "Початківцям підходить ходьба з поступовим "
        "збільшенням тривалості."
    ),
    "stretching.txt":(
        "Розтяжка підтримує гнучкість і рухливість суглобів. "
        "Статична розтяжка передбачає утримання положення. "
        "Динамічна використовує контрольовані рухи. "
        "Вправи виконують плавно, без сильного болю."
    ),
    "nutrition.txt":(
        "Збалансоване харчування забезпечує організм енергією. "
        "Білки потрібні для відновлення тканин, "
        "вуглеводи є джерелом енергії, "
        "а жири виконують важливі фізіологічні функції. "
        "Потреба у воді залежить від активності та умов."
    ),
    "recovery.txt":(
        "Відновлення допомагає організму адаптуватися "
        "до фізичних навантажень. Важливі сон, "
        "дні відпочинку та поступовість тренувань. "
        "При різкому болю, запамороченні чи болю "
        "в грудях тренування потрібно припинити."
    )
}

docs=folder/"documents"
docs.mkdir(exist_ok=True)
for name,content in documents.items():
    (docs/name).write_text(content,encoding="utf-8")

def chunks(value,size=30,overlap=5):
    words=value.split()
    output=[]
    step=size-overlap
    for start in range(0,len(words),step):
        part=words[start:start+size]
        if part:
            output.append(" ".join(part))
        if start+size>=len(words):
            break
    return output

print("Завдання 1. Підготовка документів")
print("Документів:",len(documents))
print("Завдання 2. Поділ текстів на фрагменти")

parts=[]
for file in sorted(docs.glob("*.txt")):
    for number,part in enumerate(chunks(file.read_text(encoding="utf-8")),1):
        parts.append((file.name,number,part))

print("Фрагментів:",len(parts))
print("Завдання 3. Створення embeddings")
print("Завдання 4. Створення векторного сховища")

db=sqlite3.connect(folder/"vector_store.db")
db.execute("DROP TABLE IF EXISTS chunks")
db.execute(
    "CREATE TABLE chunks(id INTEGER PRIMARY KEY, "
    "source TEXT, part INTEGER, content TEXT, embedding TEXT)"
)
stored=[]
for source,number,part in parts:
    vector=embed(part)
    db.execute(
        "INSERT INTO chunks(source,part,content,embedding) VALUES(?,?,?,?)",
        (source,number,part,json.dumps(vector))
    )
    stored.append({
        "source":source,"number":number,
        "content":part,"vector":vector
    })
db.commit()

def retrieve(question,limit=3):
    q=embed(question)
    ranked=sorted(
        stored,
        key=lambda x:similarity(q,x["vector"]),
        reverse=True
    )
    return ranked[:limit]

def rag(question):
    found=retrieve(question)
    context="\n\n".join(
        "Джерело: "+x["source"]+
        "\nТекст: "+x["content"] for x in found
    )
    answer=ask(
        "Відповідай лише на основі контексту. "
        "Якщо потрібних даних у ньому немає, "
        "напиши, що інформація відсутня.\n"
        "Контекст:\n"+context+
        "\nЗапитання:\n"+question
    )
    return found,answer

questions=[
    "Які приклади силових вправ є в документах?",
    "Яке кардіо підходить початківцям?",
    "Чим відрізняється статична розтяжка від динамічної?",
    "Навіщо потрібні білки та вуглеводи?",
    "Чому після тренувань важливий відпочинок?"
]

print("Завдання 5. Пошук інформації")
print("Завдання 6. Генерація відповіді")
print("Завдання 7. Тестування RAG")

results=[]
for i,question in enumerate(questions,1):
    found,answer=rag(question)
    sources=", ".join(dict.fromkeys(x["source"] for x in found))
    fragments="\n".join(x["content"] for x in found)
    print("\nЗапитання",i,question)
    print("Джерела:",sources)
    print("Відповідь:",answer)
    results.append([i,question,fragments,sources,answer])

with open(folder/"results.csv","w",encoding="utf-8-sig",newline="") as file:
    writer=csv.writer(file)
    writer.writerow(["№","Запит","Фрагменти","Джерела","Відповідь"])
    writer.writerows(results)

print("\nЗавдання 8. Перевірка обмежень")
unknown="У якому році відкрили спортивний клуб Сонячна Арена?"
found,unknown_answer=rag(unknown)
analysis=ask(
    "Проаналізуй поведінку RAG-системи. "
    "У базі є лише документи про тренування та харчування. "
    "Запитання: "+unknown+
    "\nВідповідь: "+unknown_answer+
    "\nЧи повідомила система про відсутність інформації? "
    "Чи є ризик вигадування? Зроби короткий висновок."
)
print("Запитання:",unknown)
print("Відповідь:",unknown_answer)
print("Аналіз:",analysis)

print("\nДодаткове порівняння")
question="Які силові вправи згадані в наших документах?"
without=ask(question)
found,with_rag=rag(question)
comparison=ask(
    "Порівняй відповіді без RAG та з RAG "
    "за точністю, повнотою, відповідністю документам. "
    "Контекст документів:\n"+
    "\n".join(x["content"] for x in found)+
    "\nБез RAG:\n"+without+
    "\nЗ RAG:\n"+with_rag
)
print("Без RAG:",without)
print("З RAG:",with_rag)
print("Порівняння:",comparison)

report=[
    "Лабораторна робота №5",
    "Тема: Побудова простої RAG-системи",
    "Предметна область: Спорт і фітнес",
    "Мета: створити систему пошуку й генерації відповідей за документами.",
    "Інструменти: Python, OpenAI API, SQLite, embeddings.",
    "Схема: Документи → Фрагменти → Embeddings → "
    "Векторне сховище → Пошук → LLM → Відповідь.",
    "Документів: "+str(len(documents)),
    "Фрагментів: "+str(len(parts))
]
for row in results:
    report.append(
        "\nЗапитання "+str(row[0])+": "+row[1]+
        "\nЗнайдені фрагменти:\n"+row[2]+
        "\nДжерела: "+row[3]+
        "\nВідповідь: "+row[4]
    )
report.extend([
    "\nПеревірка обмежень",
    "Запитання: "+unknown,
    "Відповідь: "+unknown_answer,
    "Аналіз: "+analysis,
    "\nПорівняння з RAG і без RAG",
    "Без RAG: "+without,
    "З RAG: "+with_rag,
    "Порівняння: "+comparison,
    "\nВисновок: RAG знаходить фрагменти документів "
    "та передає їх мовній моделі. Результат залежить "
    "від релевантності пошуку і повноти документів."
])
text="\n\n".join(report)
(folder/"README.md").write_text(text,encoding="utf-8")
(folder/"results.txt").write_text(text,encoding="utf-8")
(folder/".gitignore").write_text(
    ".env\n.venv/\nvenv/\n__pycache__/\n",encoding="utf-8"
)
db.close()
