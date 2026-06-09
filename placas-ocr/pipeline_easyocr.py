# Pipeline de OCR para Placas de Veiculos - usando EasyOCR
# Alunos: Caroline de Souza (220020414) e Matheus Alves  (220019306)

# Bibliotecas:
import cv2
import os
import easyocr

# O EasyOCR usa inteligencia artificial (redes neurais) para ler texto.
# Na primeira vez que rodar, ele baixa os modelos automaticamente.
# gpu=False significa que vamos usar o processador normal (sem placa de video)
print("Carregando EasyOCR... (pode demorar um pouco na primeira vez)")
leitor = easyocr.Reader(["pt", "en"], gpu=False)
print("EasyOCR carregado!\n")

# Pasta com as imagens do dataset
pasta_imagens = "images"

# Pasta onde vou salvar as placas encontradas
pasta_saida = "placas_encontradas_easyocr"
if not os.path.exists(pasta_saida):
    os.makedirs(pasta_saida)

# Lista para guardar os resultados
resultados = []

arquivos = sorted(os.listdir(pasta_imagens))

print("Iniciando processamento com EasyOCR...\n")

for nome_arquivo in arquivos:

    if not nome_arquivo.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    caminho_imagem = os.path.join(pasta_imagens, nome_arquivo)
    print(f"Processando: {nome_arquivo}")

    imagem = cv2.imread(caminho_imagem)

    if imagem is None:
        print(f"  Erro ao abrir {nome_arquivo}")
        continue

    # ETAPA 1: Pre-processamento (igual ao pipeline Tesseract)
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    imagem_desfocada = cv2.GaussianBlur(imagem_cinza, (5, 5), 0)
    bordas = cv2.Canny(imagem_desfocada, 30, 200)

    # ETAPA 2: Detectar contornos retangulares (possiveis placas)
    contornos, _ = cv2.findContours(bordas, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:20]

    placas_encontradas = []

    for contorno in contornos:
        perimetro = cv2.arcLength(contorno, True)
        aproximacao = cv2.approxPolyDP(contorno, 0.02 * perimetro, True)

        if len(aproximacao) == 4:
            x, y, largura, altura = cv2.boundingRect(aproximacao)

            if altura == 0:
                continue
            proporcao = largura / altura

            area = largura * altura
            if proporcao >= 2.0 and proporcao <= 6.0 and area > 2000:
                placas_encontradas.append((x, y, largura, altura))

    # ETAPA 3: Aplicar EasyOCR em cada placa encontrada

    # Palavras da faixa azul da placa brasileira que devemos ignorar
    palavras_ignorar = ["BR", "BRASIL", "BRAZIL", "BRA51L", "BRA5IL"]

    if len(placas_encontradas) == 0:
        print("  Nenhuma placa segmentada, tentando OCR na imagem completa...")

        # EasyOCR recebe a imagem e retorna lista de textos encontrados
        # detail=1 retorna tambem as coordenadas e a confianca de cada texto
        leituras = leitor.readtext(imagem, detail=1, paragraph=False)

        textos = []
        for (coordenadas, texto, confianca) in leituras:
            texto = texto.strip().upper()
            # So aceito se a confianca for maior que 30% e nao for palavra decorativa
            if confianca >= 0.30 and texto not in palavras_ignorar and len(texto) >= 2:
                textos.append(texto)

        texto_final = " ".join(textos)
        resultados.append(f"{nome_arquivo}: {texto_final if texto_final else '(sem resultado)'}")
        print(f"  Texto: {texto_final if texto_final else '(sem resultado)'}")

    else:
        print(f"  {len(placas_encontradas)} placa(s) detectada(s)")

        for i, (x, y, w, h) in enumerate(placas_encontradas):

            # Recorto a regiao da placa com uma pequena margem
            margem = 5
            x1 = max(0, x - margem)
            y1 = max(0, y - margem)
            x2 = min(imagem.shape[1], x + w + margem)
            y2 = min(imagem.shape[0], y + h + margem)

            recorte = imagem[y1:y2, x1:x2]

            # Salvo a placa recortada
            nome_saida = f"{os.path.splitext(nome_arquivo)[0]}_placa{i+1}.jpg"
            cv2.imwrite(os.path.join(pasta_saida, nome_saida), recorte)

            # O EasyOCR funciona bem com a imagem colorida original
            # allowlist restringe os caracteres aceitos (so letras e numeros)
            leituras = leitor.readtext(
                recorte,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                detail=1,
                paragraph=False
            )

            textos = []
            for (coordenadas, texto, confianca) in leituras:
                texto = texto.strip().upper()
                if confianca >= 0.30 and texto not in palavras_ignorar and len(texto) >= 2:
                    textos.append(texto)

            texto_final = " ".join(textos)
            resultados.append(f"{nome_arquivo} - placa {i+1}: {texto_final if texto_final else '(sem resultado)'}")
            print(f"  Placa {i+1}: {texto_final if texto_final else '(sem resultado)'}")

# ETAPA 4: Salvar resultados em arquivo .txt
arquivo_resultado = os.path.join("results", "easyocr_results.txt")
os.makedirs("results", exist_ok=True)

with open(arquivo_resultado, "w", encoding="utf-8") as f:
    f.write("Resultados OCR - EasyOCR\n")
    f.write("=" * 40 + "\n\n")
    for linha in resultados:
        f.write(linha + "\n")

print(f"\nPronto! Resultados salvos em: {arquivo_resultado}")
print(f"Placas segmentadas salvas em: {pasta_saida}/")
