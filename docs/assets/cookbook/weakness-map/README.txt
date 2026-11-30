Weakness map starter kit

A tiny stand-in for your RAG, so you can read a weakness map without a model.

    python make_data.py
    rag-titan evaluate --input data.json --golden golden.json --output report.json --k 5

make_data.py writes the golden questions and the logs of three runs. The Paris policy never
reached the search index in the first run, and the weakness map finds it.

expected/run.txt holds the real output of every command of the recipe:
https://aion7891.github.io/rag-titan/cookbook/weakness-map/
