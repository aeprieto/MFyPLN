# Guía de lecturas y recursos web — MFyPLN

**Asignatura:** Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)  
**Propósito:** reunir en un único mapa las secciones exactas de los mejores recursos abiertos (en castellano e inglés) para preparar cada tema y cada laboratorio sin perder tiempo leyendo portales completos ni adelantando contenidos de temas posteriores.

> **Ampliación opcional.** Nada de lo que hay aquí es obligatorio para aprobar: los laboratorios, las guías de grupo y los vídeos bastan. Usa esta guía para profundizar en lo que más te interese o para reforzar un tema que se te resista.

## Cómo usar esta guía

1. **No leas las webs enteras:** cada tema indica el recorte exacto que aporta valor para los descriptores de la asignatura y qué conviene aparcar para más adelante.
2. **Combina tres capas:** siempre que puedas, apoya la intuición visual (Jay Alammar, Colah, Transformer Explainer) con el rigor matemático (Lena Voita, Jurafsky y Martin, CS224N, CC6205) y el contraste en código (Dive into Deep Learning, Hugging Face, nanoGPT).
3. **Prioriza el castellano cuando exista cobertura directa:** en los Temas 0, 2, 3 y 5 dispones de material excelente en español; en los Temas 1 y 4 la frontera técnica sigue exigiendo consultar fuentes primarias en inglés.

---

## Tema 0: nivelación práctica en matrices, *softmax*, entropía cruzada y *backpropagation*

**Objetivo:** asegurar que se entiende qué es una red neuronal y cómo se entrena y se evalúa, y el dominio mínimo de operaciones matriciales, estabilidad numérica de *softmax*, contrato de `CrossEntropyLoss`, difusión, bucle de entrenamiento y construcción de modelos con `nn.Module` en PyTorch antes de abrir `Lab1_S1`.

### Mapa de lecturas por apartados

| Apartado del Tema 0 | Recurso principal | Lectura de respaldo (ES) |
| :--- | :--- | :--- |
| **0.0** Qué es una red neuronal y cómo aprende (MLP, entrenamiento y validación, sobreajuste, métricas) | `Lab0/README.md` (Bloque 0.0) + `Lab0_Nivelacion.ipynb` (Celda 7) | [Apuntes CC6205 — Cap. 5 y 6](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf). Si partes de cero, antes: [vídeos de 3Blue1Brown sobre redes neuronales](https://www.3blue1brown.com/topics/neural-networks) (EN, subtítulos en castellano) y el [curso intensivo de aprendizaje automático de Google](https://developers.google.com/machine-learning/crash-course?hl=es) |
| **0.1** Matrices, vectores, *one-hot*, similitud del coseno y difusión | `Lab0/README.md` (Bloque 0.1) + `Lab0_Nivelacion.ipynb` (Celdas 1, 2 y 5) | [Apuntes CC6205 — Cap. 5 (*Modelos lineales*)](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf). Si vienes de programar con bucles y nunca has manejado tensores: [tutorial oficial de PyTorch — *Tensors*](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) (EN) |
| **0.2** De *logits* a probabilidades (*softmax* estable) | `Lab0/README.md` (Bloque 0.2) + `Lab0_Nivelacion.ipynb` (Celda 2) | [Apuntes CC6205 — Cap. 5](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| **0.3** Entropía cruzada y contrato en PyTorch | `Lab0/README.md` (Bloque 0.3) + `Lab0_Nivelacion.ipynb` (Celda 3) | [Apuntes CC6205 — Cap. 5 y 6](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| **0.4** Gradiente, regla de la cadena y *backpropagation* | `Lab0/README.md` (Bloque 0.4) + `Lab0_Nivelacion.ipynb` (Celda 4) | [Apuntes CC6205 — Cap. 6 (*Redes neuronales*)](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| **0.5** Del cálculo suelto a un modelo: `nn.Module` y el optimizador | `Lab0/README.md` (Bloque 0.5) + `Lab0_Nivelacion.ipynb` (Celda 6) | [Tutorial oficial de PyTorch — *Build the Neural Network*](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) (EN) |

* **Nota práctica:** haz primero el **cuestionario de autodiagnóstico del Tema 0** del campus virtual para identificar qué bloques necesitas repasar y cuáles puedes saltar directamente.

---

## Tema 1: semántica distribucional e incrustación de palabras

**Objetivo:** comprender el paso de representaciones dispersas a densas, el entrenamiento de Word2Vec (Skip-gram con *negative sampling*), la geometría del significado, las analogías y las limitaciones (OOV, polisemia y sesgos con WEAT).

### Qué leer de cada web

* **Jay Alammar:** [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) (ventana deslizante, pares positivos/negativos y las dos matrices de pesos).
* **Lena Voita (*NLP Course | For You*):** [Word Embeddings](https://lena-voita.github.io/nlp_course/word_embeddings.html) (matrices de coocurrencia, PPMI, Skip-gram frente a CBOW, evaluación intrínseca/extrínseca, OOV/FastText y análisis geométrico).
* **Dive into Deep Learning (`d2l.ai`, en inglés):** [18.1 Word Embedding](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html), [18.2 Approximate Training](https://d2l.ai/chapter_natural-language-processing-pretraining/approx-training.html), [18.4 Pretraining word2vec](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec-pretraining.html), [Word Similarity and Analogy](https://d2l.ai/chapter_natural-language-processing-pretraining/similarity-analogy.html) y [Subword Embedding](https://d2l.ai/chapter_natural-language-processing-pretraining/subword-embedding.html).
* **Stanford CS224N:** [Lecture Notes Part I (SVD y Word2Vec)](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes01-wordvecs1.pdf), [Lecture Notes Part II (GloVe y evaluación)](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf) y [Lecture 2: Word Vectors (2026)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf).
* **En castellano:** [Apuntes CC6205](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) (**Cap. 2** para espacio vectorial disperso y **Cap. 7** para vectores de palabra) y [SomosNLP — Sesión 1](https://somosnlp.org/nlp-de-cero-a-cien/sesion-01).
* **Sesgos y WEAT:** capítulo *Vector Semantics and Embeddings* en [Jurafsky y Martin (Stanford)](https://web.stanford.edu/~jurafsky/slp3/) y el artículo original de Caliskan, Bryson y Narayanan (2017) en [arXiv (`1608.07187`)](https://arxiv.org/abs/1608.07187).
* **Qué aparcar:** el *LLM Course* de Hugging Face y *Transformer Explainer* (son para los Temas 3 y 4).

### Mapa de lecturas por apartados

| Apartado del Tema 1 | Lecturas más directas |
| :--- | :--- |
| Semántica distribucional y representaciones dispersas frente a densas | [CS224N Notes I](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes01-wordvecs1.pdf) + [Lena Voita](https://lena-voita.github.io/nlp_course/word_embeddings.html) + [CC6205 Cap. 2](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| Intuición y matemáticas de Word2Vec (Skip-gram y *negative sampling*) | [Jay Alammar](https://jalammar.github.io/illustrated-word2vec/) + [D2L 18.1](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html) y [18.2](https://d2l.ai/chapter_natural-language-processing-pretraining/approx-training.html) |
| Implementación y entrenamiento de Skip-gram en código | [D2L 18.4](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec-pretraining.html) + [SomosNLP Sesión 1](https://somosnlp.org/nlp-de-cero-a-cien/sesion-01) |
| Geometría del significado, similitud del coseno y analogías | [CS224N Notes II](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf) + [D2L Similarity and Analogy](https://d2l.ai/chapter_natural-language-processing-pretraining/similarity-analogy.html) + [CC6205 Cap. 7](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| Limitaciones (OOV, polisemia) y medición de sesgos (WEAT) | [Lena Voita](https://lena-voita.github.io/nlp_course/word_embeddings.html) + [Jurafsky y Martin](https://web.stanford.edu/~jurafsky/slp3/) + [Caliskan et al. (`1608.07187`)](https://arxiv.org/abs/1608.07187) |

* **Matiz técnico:** recuerda que las proyecciones 2D con t-SNE priorizan vecindarios locales y **no conservan distancias globales**, y que las analogías vectoriales ($x_b - x_a + x_c \approx x_d$) suelen requerir excluir las palabras de entrada de la búsqueda del vecino más cercano.

---

## Tema 2: modelos de secuencia (RNN, LSTM y mecanismos de atención)

**Objetivo:** entender el modelado secuencial y la perplejidad, el problema del desvanecimiento/explosión del gradiente en RNN, las arquitecturas con puertas (LSTM/GRU), los modelos *seq2seq* y el nacimiento del mecanismo de atención.

### Qué leer de cada web

* **Dive into Deep Learning (`es.d2l.ai`, en español):** [8.4 RNN](https://es.d2l.ai/chapter_recurrent-neural-networks/rnn.html), [8.5 BPTT](https://es.d2l.ai/chapter_recurrent-neural-networks/bptt.html), [8.6 Decodificación](https://es.d2l.ai/chapter_recurrent-neural-networks/decoding.html), [12.1 LSTM y GRU](https://es.d2l.ai/chapter_recurrent-modern/lstm.html) y [10.1 Consultas, claves y valores](https://es.d2l.ai/chapter_attention/queries-keys-values.html). Complemento en inglés: [12.2 Sequence-to-Sequence](https://d2l.ai/chapter_recurrent-modern/seq2seq.html).
* **Colah's Blog:** [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (intuición visual del *cell state* y las puertas).
* **Jay Alammar:** [Visualizing A Neural Machine Translation Model (Seq2seq with Attention)](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/).
* **Lena Voita:** [Language Modeling](https://lena-voita.github.io/nlp_course/language_modeling.html) (marco probabilístico, perplejidad y generación; saltar CNN/n-gramas detallados) y la **primera mitad** de [Seq2seq and Attention](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html) (hasta Bahdanau y Luong; detenerse antes de Transformer/BPE).
* **Stanford CS224N:** [Notes V (LM, RNN, GRU y LSTM)](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf), [Notes VI (Seq2seq y Atención)](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes06-NMT_seq2seq_attention.pdf) y [Lecture 4: RNN Language Models (2026)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf).
* **En castellano:** [Apuntes CC6205](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) (**Cap. 3** inicio, **Cap. 10** y **Cap. 11** secciones 11.4–11.6) y [SomosNLP — Sesión 2](https://somosnlp.org/nlp-de-cero-a-cien/sesion-02).
* **Jurafsky y Martin:** capítulo archivado [RNNs and LSTMs (agosto 2025)](https://web.stanford.edu/~jurafsky/slp3/old_aug25/13.pdf) y [diapositivas](https://web.stanford.edu/~jurafsky/slp3/slides/rnnjan25.pdf) (*teacher forcing* y clasificación de secuencias).
* **Complementos visuales breves:** [Karpathy — The Unreasonable Effectiveness of RNNs](http://karpathy.github.io/2015/05/21/rnn-effectiveness/) y [Distill.pub — Attention and Augmented RNNs](https://distill.pub/2016/augmented-rnns/) (solo *Attentional Interfaces*).
* **Qué aparcar:** *The Illustrated Transformer*, *Transformer Explainer* y el *LLM Course* de Hugging Face.

### Mapa de lecturas por apartados

| Apartado del Tema 2 | Lecturas más directas |
| :--- | :--- |
| Modelos de lenguaje, perplejidad y evaluación | [Lena Voita: Language Modeling](https://lena-voita.github.io/nlp_course/language_modeling.html) + [CS224N Notes V](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf) + [CC6205 Cap. 3](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| RNN, desenrollado, BPTT y dependencias largas | [D2L (ES) 8.4](https://es.d2l.ai/chapter_recurrent-neural-networks/rnn.html) y [8.5](https://es.d2l.ai/chapter_recurrent-neural-networks/bptt.html) + [CS224N Lecture 4](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf) + [CC6205 Cap. 10](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| Arquitecturas con puertas (LSTM y GRU) | [Colah: Understanding LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) + [D2L (ES) 12.1](https://es.d2l.ai/chapter_recurrent-modern/lstm.html) + [SomosNLP Sesión 2](https://somosnlp.org/nlp-de-cero-a-cien/sesion-02) |
| Clasificación y generación (*teacher forcing*, *pooling* y muestreo) | [Jurafsky y Martin (RNNs/LSTMs)](https://web.stanford.edu/~jurafsky/slp3/old_aug25/13.pdf) + [D2L (ES) 8.6](https://es.d2l.ai/chapter_recurrent-neural-networks/decoding.html) + [Karpathy](http://karpathy.github.io/2015/05/21/rnn-effectiveness/) |
| Modelos *seq2seq* y cuello de botella | [Jay Alammar: Seq2seq & Attention](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/) + [D2L (EN) 12.2](https://d2l.ai/chapter_recurrent-modern/seq2seq.html) + [CC6205 Cap. 11](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| Mecanismo de atención (Bahdanau y Luong) | [Lena Voita (1.ª mitad)](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html) + [CS224N Notes VI](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes06-NMT_seq2seq_attention.pdf) + [D2L (ES) 10.1](https://es.d2l.ai/chapter_attention/queries-keys-values.html) + [Distill.pub](https://distill.pub/2016/augmented-rnns/) |

* **Matiz técnico:** la clave de las LSTM es la actualización **aditiva** del *cell state* ($C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$), que abre una autopista para el gradiente —la misma idea que heredan las conexiones residuales del Transformer—.

---

## Tema 3: arquitectura Transformer

**Objetivo:** dominar la autoatención escalada y causal, la atención multicabeza, las codificaciones posicionales, la tokenización BPE, las familias arquitectónicas, la implementación de un mini-GPT y el análisis crítico de la interpretabilidad de la atención.

### Qué leer de cada web

* **Dive into Deep Learning (`es.d2l.ai`, en español):** [10.2 Puntuaciones y enmascaramiento](https://es.d2l.ai/chapter_attention/attention-scoring.html), [10.3 Autoatención y múltiples cabezas](https://es.d2l.ai/chapter_attention/multihead-attention.html), [10.4 Información posicional](https://es.d2l.ai/chapter_attention/positional-information.html), [10.5 Costo de la atención](https://es.d2l.ai/chapter_attention/attention-at-scale.html), [11.1 El bloque Transformer](https://es.d2l.ai/chapter_transformers/transformer-block.html) y [11.2 Modelos solo decodificador (GPT)](https://es.d2l.ai/chapter_transformers/gpt.html).
* **Jay Alammar:** [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) y [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/).
* **Georgia Tech:** [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (GPT-2 interactivo en el navegador).
* **Lena Voita:** **segunda mitad** de [Seq2seq and Attention](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html) (Transformer, *Self-Attention*, *Multi-Head*, FFN y BPE) y los bloques finales de [Transfer Learning](https://lena-voita.github.io/nlp_course/transfer_learning.html) (*BERT's Attention Heads* y *Residual Stream*).
* **Hugging Face LLM Course (en español):** [1.4](https://huggingface.co/learn/llm-course/es/chapter1/4), [1.5](https://huggingface.co/learn/llm-course/es/chapter1/5), [1.6](https://huggingface.co/learn/llm-course/es/chapter1/6) (familias arquitectónicas), [6.4](https://huggingface.co/learn/llm-course/es/chapter6/4) y [6.5](https://huggingface.co/learn/llm-course/es/chapter6/5) (BPE).
* **Implementación y referencia formal:** [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/), [Karpathy — Let's build GPT from scratch](https://youtu.be/kCc8FmEb1nY) / [nanoGPT](https://github.com/karpathy/nanogpt), [CS224N Lecture 5 (2026)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf), [Jurafsky y Martin Cap. 2 (2.4 BPE)](https://web.stanford.edu/~jurafsky/slp3/2.pdf) y primera mitad del [Cap. 7](https://web.stanford.edu/~jurafsky/slp3/7.pdf), [CC6205 Cap. 12](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) y [SomosNLP Sesión 3](https://somosnlp.org/nlp-de-cero-a-cien).
* **Artículos primarios clave:** Vaswani et al. (2017) [*Attention Is All You Need* (`1706.03762`)](https://arxiv.org/abs/1706.03762) (Sección 4, Tabla 1), Clark et al. (2019) [*What Does BERT Look At?* (`1906.04341`)](https://arxiv.org/abs/1906.04341), Jain y Wallace (2019) [*Attention is not Explanation* (`1902.10186`)](https://arxiv.org/abs/1902.10186) y Wiegreffe y Pinter (2019) [*Attention is not not Explanation* (`1908.04626`)](https://arxiv.org/abs/1908.04626).
* **Qué aparcar:** los capítulos de *fine-tuning* de Hugging Face (caps. 3 y 11) y el preentrenamiento masivo.

### Mapa de lecturas por apartados

| Apartado del Tema 3 | Lecturas más directas |
| :--- | :--- |
| Autoatención, escalado $1/\sqrt{d_k}$ y máscara causal | [Jay Alammar: Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) + [D2L (ES) 10.2](https://es.d2l.ai/chapter_attention/attention-scoring.html) + [CS224N Lecture 5](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) |
| Atención multicabeza (*multi-head*) | [D2L (ES) 10.3](https://es.d2l.ai/chapter_attention/multihead-attention.html) + [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) + [CC6205 Cap. 12](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) |
| Codificaciones posicionales (sinusoidales, aprendidas y RoPE) | [D2L (ES) 10.4](https://es.d2l.ai/chapter_attention/positional-information.html) + [Jay Alammar](https://jalammar.github.io/illustrated-transformer/) |
| Bloques constructivos (FFN, residuales y *LayerNorm* Pre/Post-Norm) | [D2L (ES) 11.1](https://es.d2l.ai/chapter_transformers/transformer-block.html) + [Lena Voita (2.ª mitad)](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html) + [Jurafsky y Martin Cap. 7](https://web.stanford.edu/~jurafsky/slp3/7.pdf) |
| Tokenización por subpalabras (BPE) | [HF LLM Course (ES) 6.4](https://huggingface.co/learn/llm-course/es/chapter6/4)–[6.5](https://huggingface.co/learn/llm-course/es/chapter6/5) + [Jurafsky y Martin Cap. 2](https://web.stanford.edu/~jurafsky/slp3/2.pdf) + [Lena Voita](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html) |
| Comparativa con arquitecturas recurrentes | [Vaswani et al. (Sec. 4, Tabla 1)](https://arxiv.org/abs/1706.03762) + [D2L (ES) 10.5](https://es.d2l.ai/chapter_attention/attention-at-scale.html) + [CS224N Lecture 5](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) |
| Familias arquitectónicas (encoder, decoder, encoder-decoder) | [HF LLM Course (ES) 1.4](https://huggingface.co/learn/llm-course/es/chapter1/4)–[1.6](https://huggingface.co/learn/llm-course/es/chapter1/6) + [Jay Alammar: Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) |
| Implementación y mini-modelo generativo (Lab3 y Lab4) | [D2L (ES) 11.2](https://es.d2l.ai/chapter_transformers/gpt.html) + [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) + [Karpathy / nanoGPT](https://github.com/karpathy/nanogpt) + [SomosNLP Sesión 3](https://somosnlp.org/nlp-de-cero-a-cien) |
| Interpretabilidad de la atención, ablaciones y límites | [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) + [Lena Voita: Transfer Learning](https://lena-voita.github.io/nlp_course/transfer_learning.html) + [Clark et al.](https://arxiv.org/abs/1906.04341) + [Jain y Wallace](https://arxiv.org/abs/1902.10186) + [Wiegreffe y Pinter](https://arxiv.org/abs/1908.04626) |

* **Matiz técnico:** los diagramas de 2017 usan *Post-Norm*, pero casi todos los modelos actuales usan **Pre-Norm** (`x + Sublayer(LayerNorm(x))`) por estabilidad de gradiente; además, los mapas de calor de atención son herramientas de inspección, no explicaciones causales por sí mismos.

---

## Tema 4: preentrenamiento y ajuste fino de LLM

**Objetivo:** cubrir el paradigma de transferencia de aprendizaje, objetivos autosupervisados (CLM y MLM), leyes de escalado, aprendizaje en contexto, ajuste fino supervisado (SFT), adaptación eficiente de parámetros (LoRA/QLoRA) y alineamiento (RLHF y DPO).

### Qué leer de cada web

* **Jurafsky y Martin (3.ª ed., 2026):** segunda mitad del [Cap. 7 (*Pretraining*)](https://web.stanford.edu/~jurafsky/slp3/7.pdf), [Cap. 8 (*Post-training*)](https://web.stanford.edu/~jurafsky/slp3/8.pdf) y [Cap. 9 (*Masked Language Models*)](https://web.stanford.edu/~jurafsky/slp3/9.pdf).
* **Dive into Deep Learning:** en español, [11.6 Leyes de escalado](https://es.d2l.ai/chapter_transformers/scaling-laws.html) y [9.9 Aumento de escala](https://es.d2l.ai/chapter_optimization/scaling.html); en inglés, [18.8 BERT](https://d2l.ai/chapter_natural-language-processing-pretraining/bert.html), [19.6 Fine-Tuning BERT](https://d2l.ai/chapter_natural-language-processing-applications/finetuning-bert.html) y [19.7 NLI](https://d2l.ai/chapter_natural-language-processing-applications/natural-language-inference-bert.html).
* **Hugging Face:** [LLM Course (ES) 3.1–3.4](https://huggingface.co/learn/llm-course/es/chapter3/1) (*fine-tuning* clásico), [LLM Course (EN) 11.3 (SFT)](https://huggingface.co/learn/llm-course/chapter11/3), [11.4 (LoRA)](https://huggingface.co/learn/llm-course/chapter11/4) y [12.2 (RL en LLMs)](https://huggingface.co/learn/llm-course/chapter12/2); curso práctico [*A Smol Course*](https://huggingface.co/smol-course) ([GitHub](https://github.com/huggingface/smol-course)); blogs [Illustrating RLHF](https://huggingface.co/blog/rlhf) y [From RLHF to DPO](https://huggingface.co/blog/ariG23498/rlhf-to-dpo); y documentación oficial de [PEFT](https://huggingface.co/docs/peft/index) y [TRL](https://huggingface.co/docs/trl/index).
* **Stanford CS224N (2026):** [Lecture 7: Pretraining](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf), [Lecture 8: Post-training](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf) y [Lecture 9: PEFT](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf).
* **Nathan Lambert:** [*RLHF Book*](https://rlhfbook.com/) (referencia abierta y actualizada sobre post-entrenamiento y alineamiento).
* **Transferencia clásica y recursos en castellano:** primera mitad de [Lena Voita: Transfer Learning](https://lena-voita.github.io/nlp_course/transfer_learning.html), [Jay Alammar: Illustrated BERT](https://jalammar.github.io/illustrated-bert/), [CC6205 Cap. 13 (13.3–13.11)](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf), [SomosNLP Sesión 4](https://somosnlp.org/nlp-de-cero-a-cien/sesion-04) y los talleres [Fine-tuning de LLMs](https://somosnlp.org/hackathon-2023/fine-tuning-llms) y [Entrenamiento de LLMs](https://somosnlp.org/hackathon-2024/entrenamiento_de_llms).
* **Artículos primarios clave:** [BERT (`1810.04805`)](https://arxiv.org/abs/1810.04805), [Kaplan et al. (`2001.08361`)](https://arxiv.org/abs/2001.08361), [Chinchilla (`2203.15556`)](https://arxiv.org/abs/2203.15556), [GPT-3 (`2005.14165`)](https://arxiv.org/abs/2005.14165), [LoRA (`2106.09685`)](https://arxiv.org/abs/2106.09685), [QLoRA (`2305.14314`)](https://arxiv.org/abs/2305.14314), [InstructGPT (`2203.02155`)](https://arxiv.org/abs/2203.02155) y [DPO (`2305.18290`)](https://arxiv.org/abs/2305.18290).

### Mapa de lecturas por apartados

| Apartado del Tema 4 | Lecturas más directas |
| :--- | :--- |
| Paradigma de transferencia de aprendizaje (*pretrain–finetune*) | [Lena Voita (1.ª mitad)](https://lena-voita.github.io/nlp_course/transfer_learning.html) + [Jay Alammar: Illustrated BERT](https://jalammar.github.io/illustrated-bert/) + [CC6205 Cap. 13](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf) + [SomosNLP Sesión 4](https://somosnlp.org/nlp-de-cero-a-cien/sesion-04) |
| Objetivos autosupervisados (CLM, MLM / BERT y *denoising*) | [Jurafsky y Martin Cap. 7](https://web.stanford.edu/~jurafsky/slp3/7.pdf) y [9](https://web.stanford.edu/~jurafsky/slp3/9.pdf) + [CS224N Lecture 7](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf) + [D2L 18.8](https://d2l.ai/chapter_natural-language-processing-pretraining/bert.html) + [BERT](https://arxiv.org/abs/1810.04805) |
| Leyes de escalado (Kaplan, Chinchilla y cómputo óptimo) | [D2L (ES) 11.6](https://es.d2l.ai/chapter_transformers/scaling-laws.html) y [9.9](https://es.d2l.ai/chapter_optimization/scaling.html) + [Kaplan et al.](https://arxiv.org/abs/2001.08361) + [Chinchilla](https://arxiv.org/abs/2203.15556) |
| Aprendizaje en contexto (*prompting*, *zero/few-shot*) | [Jurafsky y Martin Cap. 8](https://web.stanford.edu/~jurafsky/slp3/8.pdf) + [GPT-3 (`2005.14165`)](https://arxiv.org/abs/2005.14165) + [CS224N Lecture 9](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) |
| Ajuste fino supervisado (SFT e *instruction tuning*) | [HF LLM Course 11.3](https://huggingface.co/learn/llm-course/chapter11/3) + [HF (ES) 3.1–3.4](https://huggingface.co/learn/llm-course/es/chapter3/1) + [D2L 19.6](https://d2l.ai/chapter_natural-language-processing-applications/finetuning-bert.html) + [InstructGPT](https://arxiv.org/abs/2203.02155) |
| Métodos eficientes en parámetros (PEFT, LoRA y QLoRA) | [HF LLM Course 11.4](https://huggingface.co/learn/llm-course/chapter11/4) + [CS224N Lecture 9](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) + [Docs PEFT](https://huggingface.co/docs/peft/index) + [LoRA](https://arxiv.org/abs/2106.09685) + [QLoRA](https://arxiv.org/abs/2305.14314) |
| Alineamiento con preferencias (RLHF y DPO) | [*RLHF Book*](https://rlhfbook.com/) + [CS224N Lecture 8](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf) + [HF Blog: RLHF](https://huggingface.co/blog/rlhf) y [DPO](https://huggingface.co/blog/ariG23498/rlhf-to-dpo) + [HF 12.2](https://huggingface.co/learn/llm-course/chapter12/2) + [DPO](https://arxiv.org/abs/2305.18290) |
| Práctica Lab5 (adaptación de dominio y verificación) | [*A Smol Course*](https://github.com/huggingface/smol-course) + [Docs PEFT](https://huggingface.co/docs/peft/index) + [Docs TRL](https://huggingface.co/docs/trl/index) + [SomosNLP](https://somosnlp.org/hackathon-2023/fine-tuning-llms) |

* **Matiz técnico:** los modelos modernos suelen sobreentrenarse deliberadamente más allá del óptimo de Chinchilla para reducir el **coste de inferencia**; además, al evaluar un *fine-tuning* conviene medir siempre el **olvido catastrófico** sobre tareas generales.

---

## Tema 5: capacidades, limitaciones, ética y regulación

**Objetivo:** evaluar críticamente *benchmarks*, capacidades emergentes, alucinaciones y riesgos técnicos, y dominar el marco ético y normativo vigente en Europa (Reglamento de IA 2024/1689, reforma Ómnibus 2026/1744 y obligaciones de proveedores GPAI).

### Qué leer de cada web

* **Evaluación y limitaciones técnicas:** [CS224N Lecture 11 (Evaluation)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture11-evaluation.pdf) y [Lecture 10 (citas alucinadas)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf); [HF LLM Course (ES) 1.8](https://huggingface.co/learn/llm-course/es/chapter1/8) y [11.5 (EN)](https://huggingface.co/learn/llm-course/chapter11/5); [Jurafsky y Martin (Sec. 7.7)](https://web.stanford.edu/~jurafsky/slp3/old_jan26/ed3book.pdf) y [Cap. 14 archivado](https://web.stanford.edu/~jurafsky/slp3/old_aug24/14.pdf); y los paneles de Stanford CRFM: [HELM](https://crfm.stanford.edu/helm/) y [FMTI](https://crfm.stanford.edu/fmti/).
* **Marco normativo europeo (en castellano):** [Reglamento (UE) 2024/1689 en EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj?locale=es) / [BOE (`DOUE-L-2024-81079`)](https://www.boe.es/buscar/doc.php?id=DOUE-L-2024-81079) (arts. 5, 50, 51–56 y Anexos XI–XIII) y [Reglamento (UE) 2026/1744 — Ómnibus digital sobre IA en BOE (`DOUE-L-2026-81147`)](https://www.boe.es/buscar/doc.php?id=DOUE-L-2026-81147).
* **Comisión Europea y AESIA (en castellano):** [Directrices para proveedores GPAI](https://digital-strategy.ec.europa.eu/es/policies/guidelines-gpai-providers), [Código de buenas prácticas GPAI](https://digital-strategy.ec.europa.eu/es/policies/contents-code-gpai), [Plantilla de resumen de datos de entrenamiento (art. 53.1.d)](https://digital-strategy.ec.europa.eu/es/library/explanatory-notice-and-template-public-summary-training-content-general-purpose-ai-models), [Directrices éticas para una IA fiable](https://digital-strategy.ec.europa.eu/es/library/ethics-guidelines-trustworthy-ai) y las [Guías prácticas y listas de comprobación de la AESIA](https://aesia.digital.gob.es/es/guias) (orientativas y no vinculantes; consultad la versión vigente).
* **Seguridad y gestión de riesgos:** [NIST AI 600-1 (*Generative AI Profile*)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) (Sec. 2, Sec. 3 y Apéndice A), [*International AI Safety Report 2026* (`2602.21012`)](https://arxiv.org/abs/2602.21012) y el [*Informe preliminar del Panel Científico Internacional Independiente sobre IA* (ONU, 2026, ES)](https://www.un.org/independent-international-scientific-panel-ai/sites/default/files/2026-07/es_Preliminary%20Report.pdf) (Sec. 2.1).
* **Artículos primarios clave:** [Wei et al. (`2206.07682`)](https://arxiv.org/abs/2206.07682) frente a [Schaeffer et al. (`2304.15004`)](https://arxiv.org/abs/2304.15004); [Huang et al. (`2311.05232v2`)](https://arxiv.org/html/2311.05232v2) y [Zhang et al. (ACL 2025)](https://aclanthology.org/2025.cl-4.9.pdf); [*Stochastic Parrots*](https://archive.org/details/stochastic-parrots-3442188.3445922); y, para el Lab6, [*Model Cards* (`1810.03993`)](https://arxiv.org/abs/1810.03993) y [*Datasheets for Datasets* (`1803.09010`)](https://arxiv.org/abs/1803.09010).
* **Qué queda fuera:** D2L, CC6205, Lena Voita, Jay Alammar y *Transformer Explainer* no cubren este tema.

### Mapa de lecturas por apartados

| Apartado del Tema 5 | Lecturas más directas |
| :--- | :--- |
| Evaluación holística, *benchmarks* y capacidades emergentes | [CS224N Lecture 11](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture11-evaluation.pdf) + [HF LLM Course 11.5](https://huggingface.co/learn/llm-course/chapter11/5) + [HELM](https://crfm.stanford.edu/helm/) + [Wei et al.](https://arxiv.org/abs/2206.07682) y [Schaeffer et al.](https://arxiv.org/abs/2304.15004) |
| Limitaciones técnicas, alucinaciones y calibración | [Huang et al.](https://arxiv.org/html/2311.05232v2) + [Zhang et al. (ACL 2025)](https://aclanthology.org/2025.cl-4.9.pdf) + [Jurafsky y Martin (Cap. 14)](https://web.stanford.edu/~jurafsky/slp3/old_aug24/14.pdf) + [CS224N Lecture 10](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf) |
| Sesgos socio-técnicos, ética y crítica de modelos a gran escala | [Directrices IA fiable (CE)](https://digital-strategy.ec.europa.eu/es/library/ethics-guidelines-trustworthy-ai) + [HF (ES) 1.8](https://huggingface.co/learn/llm-course/es/chapter1/8) + [*Stochastic Parrots*](https://archive.org/details/stochastic-parrots-3442188.3445922) + [Jurafsky y Martin (Sec. 7.7)](https://web.stanford.edu/~jurafsky/slp3/old_jan26/ed3book.pdf) |
| Seguridad técnica y gestión de riesgos en IA generativa | [NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) + [*International AI Safety Report 2026*](https://arxiv.org/abs/2602.21012) + [Informe Panel Científico ONU (ES)](https://www.un.org/independent-international-scientific-panel-ai/sites/default/files/2026-07/es_Preliminary%20Report.pdf) |
| Marco regulatorio europeo: RIA 2024/1689 y reforma 2026/1744 | [RIA en EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj?locale=es) + [Ómnibus 2026/1744 en BOE](https://www.boe.es/buscar/doc.php?id=DOUE-L-2026-81147) |
| Obligaciones GPAI, riesgo sistémico y cumplimiento práctico | [Directrices GPAI (CE)](https://digital-strategy.ec.europa.eu/es/policies/guidelines-gpai-providers) + [Código de buenas prácticas GPAI](https://digital-strategy.ec.europa.eu/es/policies/contents-code-gpai) + [Guías prácticas AESIA y listas de comprobación (versión vigente)](https://aesia.digital.gob.es/es/guias) + [FMTI](https://crfm.stanford.edu/fmti/) |
| Práctica Lab6: documentación técnica, auditoría y cumplimiento | [Plantilla art. 53.1.d](https://digital-strategy.ec.europa.eu/es/library/explanatory-notice-and-template-public-summary-training-content-general-purpose-ai-models) + [Anexos XI y XII del RIA](https://www.boe.es/buscar/doc.php?id=DOUE-L-2024-81079) + [*Model Cards*](https://arxiv.org/abs/1810.03993) + [*Datasheets*](https://arxiv.org/abs/1803.09010) + [NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) |

* **Matiz técnico-jurídico:** distingue siempre entre obligaciones de **sistemas de alto riesgo** (por caso de uso) y obligaciones de **modelos GPAI** (plenamente aplicables y sancionables desde agosto de 2026), y ten presente cuándo un *fine-tuning* sustancial puede convertir a quien adapta un modelo en proveedor a efectos del RIA.