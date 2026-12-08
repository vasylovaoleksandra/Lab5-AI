
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import os
import json
import sqlite3
import math
import csv

folder=Path(__file__).resolve().parent
load_dotenv(folder/".env")
key=os.getenv("OPENAI_API_KEY")
if not key:
    raise SystemExit("Не знайдено OPENAI_API_KEY у файлі .env")

client=OpenAI(api_key=key)
llm="gpt-4o-mini"
embedding_model="text-embedding-3-small"

documents={
"strength.txt":"""Силові тренування спрямовані на розвиток м'язової сили та підтримання м'язової маси. Приклади силових вправ: присідання, випади, віджимання, підтягування та вправи з гантелями. Для початківців важливо спочатку освоїти техніку вправ. Навантаження потрібно збільшувати поступово. Між важкими тренуваннями однакових груп м'язів необхідно передбачати відновлення. Силові вправи можна виконувати вдома або в спортивному залі. Для домашніх занять використовують власну вагу, гантелі та еластичні стрічки.""",

"cardio.txt":"""Кардіотренування сприяють розвитку витривалості та підтриманню роботи серцево-судинної системи. Поширені види кардіо: ходьба, біг, плавання, велосипед, танці та стрибки зі скакалкою. Початківцям можна розпочати зі швидкої ходьби. Інтенсивність і тривалість кардіо слід збільшувати поступово. Помірна активність може бути зручнішою для людей без попередньої спортивної підготовки. Регулярність занять важлива для довгострокового результату.""",

"stretching.txt":"""Розтяжка допомагає підтримувати гнучкість та рухливість суглобів. Вона може бути статичною або динамічною. Динамічні рухи часто використовують під час розминки. Статичну розтяжку виконують плавно, утримуючи положення без сильного болю. Різкі рухи та надмірний тиск небажані. Розтяжка доповнює силові й кардіотренування, але не замінює їх. Рухливість важливо розвивати поступово.""",

"nutrition.txt":"""Збалансоване харчування забезпечує організм енергією та поживними речовинами. Білки потрібні для підтримання й відновлення тканин. Вуглеводи забезпечують енергію під час фізичної активності. Жири виконують важливі фізіологічні функції. У раціоні корисно поєднувати різні групи продуктів. Потреба у воді залежить від людини, температури та фізичних навантажень. Для підтримання здоров'я важливі регулярність харчування та достатня кількість поживних речовин.""",

"recovery.txt":"""Відновлення є важливою складовою фізичних тренувань. Сон допомагає організму адаптуватися до навантаження. Недостатній відпочинок може призводити до втоми та погіршення результатів. Початківцям варто уникати різкого збільшення інтенсивності тренувань. Під час занять потрібно звертати увагу на самопочуття. Якщо виникають різкий біль, запаморочення або біль у грудях, необхідно припинити фізичне навантаження. План тренувань має містити час для відпочинку."""
}

docs_folder=folder/"documents"
docs_folder.mkdir(exist_ok=True)
for name,content in documents.items():
    (docs_folder/name).write_text(content,encoding="utf-8")

def chunks_from_text(text,size=35,overlap=8):
    words=text.split()
    parts=[]
    step=size-overlap
    for start in range(0,len(words),step):
        part=words[start:start+size]
        if part:
            parts.append(" ".join(part))
        if start+size>=len(words):
            break
    return parts

def embedding(text):
    response=client.embeddings.create(
        model=embedding_model,
        input=text
    )
    return response.data[0].embedding

def cosine(a,b):
    dot=sum(x*y for x,y in zip(a,b))
    na=math.sqrt(sum(x*x for x in a))
    nb=math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0

def generate(prompt):
    response=client.chat.completions.create(
        model=llm,
        messages=[
            {"role":"system","content":
             "Відповідай українською мовою. "
             "Якщо потрібно використовувати контекст, "
             "не вигадуй інформацію поза ним."},
            {"role":"user","content":prompt}
        ],
        max_tokens=450
    )
    return response.choices[0].message.content or ""

db=sqlite3.connect(str(folder/"vector_store.db"))
db.execute("DROP TABLE IF EXISTS chunks")
db.execute("""
CREATE TABLE chunks(
id INTEGER PRIMARY KEY,
source TEXT,
text TEXT,
vector TEXT
)
""")

all_chunks=[]
for file in sorted(docs_folder.glob("*.txt")):
    content=file.read_text(encoding="utf-8")
    for i,part in enumerate(chunks_from_text(content),1):
        all_chunks.append({
            "source":file.name,
            "number":i,
            "text":part
        })

print("Завдання 1. Підготовка документів")
print("Документів:",len(documents))

print("\nЗавдання 2. Поділ на chunks")
print("Фрагментів:",len(all_chunks))

print("\nЗавдання 3. Створення embeddings")
print("Завдання 4. Векторне сховище")

for i,part in enumerate(all_chunks,1):
    vector=embedding(part["text"])
    db.execute(
        "INSERT INTO chunks(source,text,vector) VALUES(?,?,?)",
        (part["source"],part["text"],json.dumps(vector))
    )
    print(i,part["source"],"Chunk",part["number"])
db.commit()

stored=[]
for source,content,vector in db.execute(
    "SELECT source,text,vector FROM chunks"
):
    stored.append({
        "source":source,
        "text":content,
        "vector":json.loads(vector)
    })

def retrieve(question,k=3):
    query_vector=embedding(question)
    found=[]
    for item in stored:
        score=cosine(query_vector,item["vector"])
        found.append({
            "source":item["source"],
            "text":item["text"],
            "score":score
        })
    return sorted(found,key=lambda x:x["score"],reverse=True)[:k]

def rag(question):
    found=retrieve(question)
    context="\n\n".join(
        f"Джерело: {item['source']}\n{item['text']}"
        for item in found
    )
    prompt=(
        "Дай відповідь на запитання тільки за наведеним контекстом. "
        "Якщо інформації недостатньо, напиши: "
        "'У наданих документах немає достатньої інформації'. "
        "Не використовуй зовнішні знання.\n\n"
        "Контекст:\n"+context+
        "\n\nЗапитання:\n"+question
    )
    answer=generate(prompt)
    return found,answer

questions=[
    "Які вправи належать до силових тренувань?",
    "Які види кардіотренувань підходять початківцям?",
    "Чим відрізняється статична розтяжка від динамічної?",
    "Навіщо організму потрібні білки та вуглеводи?",
    "Чому важливий відпочинок після тренувань?"
]

results=[]
print("\nЗавдання 5. Пошук релевантних фрагментів")
print("Завдання 6. Формування відповідей через LLM")
print("Завдання 7. Перевірка п'яти запитань")

for i,question in enumerate(questions,1):
    found,answer=rag(question)
    sources=", ".join(dict.fromkeys(x["source"] for x in found))
    fragments="\n".join(x["text"] for x in found)
    print(f"\nЗапитання {i}: {question}")
    print("Джерела:",sources)
    print("Відповідь:",answer)
    results.append({
        "number":i,
        "question":question,
        "fragments":fragments,
        "sources":sources,
        "answer":answer
    })

with open(folder/"results.csv","w",encoding="utf-8-sig",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["№","Запит","Знайдений фрагмент","Джерело","Відповідь LLM"])
    for item in results:
        writer.writerow([
            item["number"],item["question"],
            item["fragments"],item["sources"],item["answer"]
        ])

print("\nЗавдання 8. Обмеження RAG")
unknown="Якого року засновано спортивний клуб Атлетик-Плюс у Львові?"
found,unknown_answer=rag(unknown)

print("Запитання:",unknown)
print("Джерела:",", ".join(x["source"] for x in found))
print("Відповідь:",unknown_answer)

analysis=generate(
    "Проаналізуй поведінку RAG-системи. "
    "У базі документів є тільки матеріали про силові тренування, "
    "кардіо, розтяжку, харчування та відновлення. "
    "Запитання: "+unknown+
    "\nВідповідь моделі: "+unknown_answer+
    "\nОціни, чи вигадана інформація, "
    "чи модель повідомила про відсутність даних. "
    "Поясни важливість перевірки контексту. "
    "Не стверджуй, що модель не вигадала фактів, "
    "якщо це не підтверджено."
)
print("Аналіз:",analysis)

print("\nДодаткове завдання. Порівняння без RAG і з RAG")
test_question="Які силові вправи згадуються у навчальних документах?"
without_rag=generate(test_question)
with_found,with_rag=rag(test_question)

comparison=generate(
    "Порівняй два результати за точністю, повнотою, "
    "відповідністю документам та можливими вигадками. "
    "Врахуй, що RAG використовує наведений контекст.\n"
    "Контекст:\n"+
    "\n".join(x["text"] for x in with_found)+
    "\nБез RAG:\n"+without_rag+
    "\nЗ RAG:\n"+with_rag+
    "\nСформулюй короткий висновок."
)

print("Без RAG:",without_rag)
print("З RAG:",with_rag)
print("Порівняння:",comparison)

report=[]
report.append("# Лабораторна робота №5")
report.append("Тема: Побудова простої RAG-системи")
report.append("Предметна область: Спорт і фітнес")
report.append(
    "Мета: дослідити embeddings, векторне сховище, "
    "пошук релевантних фрагментів і генерацію відповідей."
)
report.append(
    "\n## Використані інструменти\n"
    "Python, OpenAI API, GPT-4o-mini, text-embedding-3-small, SQLite."
)
report.append(
    "\n## Схема роботи\n"
    "Документи → Chunks → Embeddings → SQLite → "
    "Пошук → Контекст → LLM → Відповідь"
)
report.append(
    f"\n## Документи\nСтворено {len(documents)} документів "
    f"та {len(all_chunks)} фрагментів."
)
report.append("\n## Результати запитів")
for item in results:
    report.append(
        f"\n### {item['number']}. {item['question']}\n"
        f"Джерела: {item['sources']}\n\n"
        f"Знайдені фрагменти:\n{item['fragments']}\n\n"
        f"Відповідь LLM:\n{item['answer']}"
    )
report.append(
    "\n## Перевірка обмежень RAG\n"
    f"Запитання: {unknown}\n\n"
    f"Відповідь: {unknown_answer}\n\n"
    f"Аналіз: {analysis}"
)
report.append(
    "\n## Порівняння без RAG і з RAG\n"
    f"Запитання: {test_question}\n\n"
    f"Без RAG: {without_rag}\n\n"
    f"З RAG: {with_rag}\n\n"
    f"Порівняння: {comparison}"
)
report.append(
    "\n## Висновок\n"
    "Реалізована RAG-система використовує embeddings "
    "для пошуку фрагментів навчальних документів. "
    "Знайдені фрагменти передаються мовній моделі для "
    "створення відповіді. Якість результату залежить "
    "від релевантності пошуку й повноти бази документів."
)

(folder/"README.md").write_text(
    "\n\n".join(report),encoding="utf-8"
)
(folder/"results.txt").write_text(
    "\n\n".join(report[6:]),encoding="utf-8"
)
(folder/".gitignore").write_text(
    ".env\n.venv/\nvenv/\n__pycache__/\n",encoding="utf-8"
)
db.close()
