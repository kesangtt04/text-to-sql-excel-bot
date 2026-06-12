# Text to SQL Excel Bot

Ung dung web giup hoi dap du lieu Excel bang tieng Viet: upload file, tu dong doc schema, sinh SQL, chay tren SQLite va tra ve bang ket qua kem bieu do phu hop.

Demo public: https://minioo.online/

## Demo screenshots

### Top ranking + horizontal bar chart

![Top sales bar chart](docs/screenshots/demo-top-sales-bar.png)

### Time series + line chart

![Monthly orders line chart](docs/screenshots/demo-monthly-line.png)

## Tinh nang chinh

- Upload Excel/CSV va luu thanh bang SQLite.
- Hoi bang tieng Viet, sinh SQL va chay truc tiep.
- RAG theo schema, entity value index va query memory de tra loi on dinh hon.
- Kiem tra SQL truoc khi chay: validate cot, guard query nguy hiem, transpile mot so cu phap ve SQLite.
- An SQL mac dinh; nguoi dung bam `Xem SQL` moi hien SQL.
- Tu dong ve bieu do:
  - Bar ngang cho cau ranking/top, vi du `top 5 sale co doanh thu cao nhat`.
  - Line chart cho cau theo thoi gian, vi du `so don qua cac thang`.
- Trang `Day & Test` de day cau hoi mau va kiem tra vong doi RAG/SQL.
- Dang nhap bang JWT va tai khoan admin local.

## Cau truc project

```text
app/                 FastAPI app, auth, SQL/RAG services
static/              UI dang duoc serve truc tiep boi FastAPI
tests/               Regression tests cho RAG, SQL validation, retrieval
scripts/             Script tien ich local
docs/screenshots/    Anh demo cho README
.env.example         Mau cau hinh moi truong
requirements.txt     Python dependencies
```

Thu muc runtime nhu `memory/`, `data/`, `uploads/`, `analysis/` khong duoc commit vi chua database, file upload va cache sinh tu du lieu that.

## Cai dat local

```powershell
git clone https://github.com/kesangtt04/text-to-sql-excel-bot.git
cd text-to-sql-excel-bot

python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
```

Mo `.env` va dien API key/model phu hop. File `.env` khong duoc commit.

## Tao tai khoan admin

```powershell
python -m app.create_admin --username admin --password "your-password"
```

## Chay app

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Mo trinh duyet:

```text
http://localhost:8000
```

## Cach test nhanh

```powershell
python -m py_compile app/main.py app/routers/pages.py
pytest
```

Mot so cau hoi mau sau khi upload bang sale:

```text
top 5 sale co doanh thu cao nhat
top 5 cong ty doanh thu cao nhat
so don qua cac thang
doanh thu theo thang
```

## Luu y bao mat

- Khong commit `.env`, database SQLite, file upload hoac script deploy co thong tin server.
- Neu deploy production, doi `JWT_SECRET`/`SECRET_KEY` trong `.env`.
- Chi nen cap quyen upload va hoi dap cho user noi bo.
