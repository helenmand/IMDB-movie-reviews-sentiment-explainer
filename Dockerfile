# use lightweight python base
FROM python:3.10-slim

# set working dir
WORKDIR /app

# install system dependencies for HF downloads
RUN apt-get update && apt-get install -y git curl && rm -rf /var/lib/apt/lists/*

# copy app and requirements
COPY requirements.txt .
COPY . .

# install python deps
RUN pip install --no-cache-dir -r requirements.txt

# expose streamlit port
EXPOSE 8501

# run app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
