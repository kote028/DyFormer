FROM python:3.11.16-slim
WORKDIR /work
RUN apt-get update && apt-get install -y --no-install-recommends curl
COPY requirements.txt .
RUN pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY . .
CMD ["python","-m","pytest","-q"]
