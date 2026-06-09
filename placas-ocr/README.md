# OCR de Placas de Veículos

Trabalho da disciplina de Processamento de Imagens — 9° semestre de Engenharia da Computação.

Alunos: Caroline de Souza (220020414) e Matheus Alves  (220019306)

O objetivo é detectar placas de veículos em fotos e usar OCR (reconhecimento de caracteres) para ler o texto delas.

---

## O que o projeto faz

1. Carrega cada imagem do dataset
2. Converte para escala de cinza e detecta bordas (Canny)
3. Encontra contornos retangulares com proporção de placa (largura maior que a altura)
4. Recorta a região da placa
5. Aplica OCR com Tesseract ou EasyOCR
6. Salva os textos lidos em arquivos `.txt`

