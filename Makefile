export PYTHONPATH := src

data:
	python -m upi_shield.simulate
train:
	python -m upi_shield.train
demo:
	python -m upi_shield.demo
test:
	python -m pytest -q
api:
	uvicorn api.main:app --reload
dashboard:
	streamlit run app/dashboard.py
all: data train test demo
