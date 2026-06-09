# OCR de Placas Veiculares

Trabalho da disciplina de Processamento de Imagens — 9° semestre de Engenharia da Computação.

O objetivo é detectar placas de veículos em fotos e usar OCR (reconhecimento de caracteres) para ler o texto delas.

---

## O que o projeto faz

1. Carrega cada imagem do dataset
2. Converte para escala de cinza e detecta bordas (Canny)
3. Encontra contornos retangulares com proporção de placa (largura maior que a altura)
4. Recorta a região da placa
5. Aplica OCR com Tesseract ou EasyOCR
6. Salva os textos lidos em arquivos `.txt`

---

## Estrutura de pastas

```
placas-ocr/
├── images/                          <- imagens do dataset (20 fotos)
├── pipeline_tesseract.py            <- pipeline usando Tesseract
├── pipeline_easyocr.py              <- pipeline usando EasyOCR
├── results/
│   ├── tesseract_results.txt        <- textos lidos pelo Tesseract
│   └── easyocr_results.txt          <- textos lidos pelo EasyOCR
├── placas_encontradas_tesseract/    <- recortes das placas (Tesseract)
├── placas_encontradas_easyocr/      <- recortes das placas (EasyOCR)
└── requirements.txt
```

---

## Como instalar e rodar

### 1. Instalar Python 3.11
https://www.python.org/downloads/

### 2. Instalar o Tesseract OCR
Baixar o instalador em: https://github.com/UB-Mannheim/tesseract/wiki

Instalar no caminho padrão: `C:\Program Files\Tesseract-OCR\`

### 3. Instalar as bibliotecas Python

```bash
pip install -r requirements.txt
```

### 4. Rodar os pipelines

```bash
# Pipeline com Tesseract
python pipeline_tesseract.py

# Pipeline com EasyOCR
python pipeline_easyocr.py
```

---

## Sobre as ferramentas de OCR

**Tesseract** é um motor de OCR clássico, muito usado e bem documentado.
Funciona melhor quando a imagem está limpa e bem pré-processada.
Configurei com `--psm 8` (lê como uma única palavra) e só aceita letras e números.

**EasyOCR** usa inteligência artificial (redes neurais) para reconhecer texto.
É mais robusto com imagens de baixa qualidade ou com ângulos diferentes.
Na primeira execução, baixa automaticamente os modelos (~200MB).

---

## Observações sobre os resultados

A detecção de placas foi feita com OpenCV puro (sem modelo treinado),
o que funciona bem para placas frontais e bem iluminadas, mas pode
falhar em fotos com ângulo, reflexo ou placa pequena na imagem.

Quando nenhuma placa é detectada, o OCR é aplicado na imagem inteira como fallback.
