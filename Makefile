.PHONY: install run test
install:
	pip install -r requirements.txt
run:
	streamlit run app.py
test:
	pytest -q
