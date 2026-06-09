# Pipeline de OCR para Placas Veiculares - usando Tesseract
# Alunos: Caroline de Souza (220020414) e Matheus Alves  (220019306)

# Bibliotecas:
import cv2
import os
import pytesseract

# Diz onde o Tesseract está instalado no computador
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Pasta com as imagens do dataset
pasta_imagens = "images"

# Pasta onde vou salvar as placas encontradas
pasta_saida = "placas_encontradas_tesseract"
if not os.path.exists(pasta_saida):
    os.makedirs(pasta_saida)

# Lista para guardar os resultados de todas as imagens
resultados = []

# Pego todos os arquivos de imagem da pasta
arquivos = sorted(os.listdir(pasta_imagens))

print("Iniciando processamento com Tesseract...\n")

for nome_arquivo in arquivos:

    # Pula arquivos que nao sao imagens
    if not nome_arquivo.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    caminho_imagem = os.path.join(pasta_imagens, nome_arquivo)
    print(f"Processando: {nome_arquivo}")

    # Carrego a imagem
    imagem = cv2.imread(caminho_imagem)

    if imagem is None:
        print(f"  Erro ao abrir {nome_arquivo}")
        continue

    # ETAPA 1: Pre-processamento
    # Converto para escala de cinza porque o OCR funciona melhor em imagens sem cor
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    # Aplico um desfoque leve para reduzir ruido da imagem
    imagem_desfocada = cv2.GaussianBlur(imagem_cinza, (5, 5), 0)

    # Canny detecta as bordas da imagem - util para encontrar os contornos de objetos retangulares como placas
    bordas = cv2.Canny(imagem_desfocada, 30, 200)

    # ETAPA 2: Encontrar contornos (bordas fechadas)
    # Cada contorno e um conjunto de pontos que formam um objeto
    contornos, _ = cv2.findContours(bordas, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Ordeno do maior para o menor (placas sao regioes relativamente grandes)
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:20]

    placas_encontradas = []

    for contorno in contornos:

        # Aproximo o contorno como um poligono
        perimetro = cv2.arcLength(contorno, True)
        aproximacao = cv2.approxPolyDP(contorno, 0.02 * perimetro, True)

        # Se tem 4 lados, pode ser uma placa (formato retangular)
        if len(aproximacao) == 4:
            x, y, largura, altura = cv2.boundingRect(aproximacao)

            # Calculo a proporcao largura/altura
            # Placas brasileiras sao mais largas do que altas (proporcao ~2 a 5)
            if altura == 0:
                continue
            proporcao = largura / altura

            # Filtro por tamanho minimo e proporcao de placa
            area = largura * altura
            if proporcao >= 2.0 and proporcao <= 6.0 and area > 2000:
                placas_encontradas.append((x, y, largura, altura))

    # ETAPA 3: Extrair e aplicar OCR em cada placa encontrada
    if len(placas_encontradas) == 0:
        # Nenhuma placa detectada - aplico OCR direto na imagem toda
        print("  Nenhuma placa segmentada, tentando OCR na imagem completa...")

        # Binarizacao: transforma em preto e branco para o OCR
        _, binaria = cv2.threshold(imagem_cinza, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Configuracao do Tesseract: psm 6 = bloco de texto uniforme
        texto = pytesseract.image_to_string(binaria, config="--psm 6")
        texto = texto.strip()

        resultados.append(f"{nome_arquivo}: {texto if texto else '(sem resultado)'}")
        print(f"  Texto: {texto if texto else '(sem resultado)'}")

    else:
        print(f"  {len(placas_encontradas)} placa(s) detectada(s)")

        for i, (x, y, w, h) in enumerate(placas_encontradas):

            # Recorto a regiao da placa
            margem = 5
            x1 = max(0, x - margem)
            y1 = max(0, y - margem)
            x2 = min(imagem.shape[1], x + w + margem)
            y2 = min(imagem.shape[0], y + h + margem)

            recorte = imagem[y1:y2, x1:x2]

            # Pre-processo o recorte para melhorar o OCR
            recorte_cinza = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)

            # Redimensiono para uma altura padrao - ajuda o Tesseract a ler
            nova_altura = 80
            escala = nova_altura / recorte_cinza.shape[0]
            nova_largura = int(recorte_cinza.shape[1] * escala)
            recorte_maior = cv2.resize(recorte_cinza, (nova_largura, nova_altura))

            # Binarizacao adaptativa: lida melhor com sombras e luz desigual
            binaria = cv2.adaptiveThreshold(
                recorte_maior, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 15, 4
            )

            # Salvo a placa segmentada como imagem
            nome_saida = f"{os.path.splitext(nome_arquivo)[0]}_placa{i+1}.jpg"
            cv2.imwrite(os.path.join(pasta_saida, nome_saida), recorte)

            # Aplico OCR - psm 8 = palavra unica (ideal para placa)
            # Whitelist: so aceita letras e numeros (ignorar simbolos estranhos)
            config_tesseract = "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            texto = pytesseract.image_to_string(binaria, config=config_tesseract)
            texto = texto.strip().replace("\n", "").replace(" ", "")

            resultados.append(f"{nome_arquivo} - placa {i+1}: {texto if texto else '(sem resultado)'}")
            print(f"  Placa {i+1}: {texto if texto else '(sem resultado)'}")

# ETAPA 4: Salvar todos os resultados em um arquivo .txt
arquivo_resultado = os.path.join("results", "tesseract_results.txt")
os.makedirs("results", exist_ok=True)

with open(arquivo_resultado, "w", encoding="utf-8") as f:
    f.write("Resultados OCR - Tesseract\n")
    f.write("=" * 40 + "\n\n")
    for linha in resultados:
        f.write(linha + "\n")

print(f"\nPronto! Resultados salvos em: {arquivo_resultado}")
print(f"Placas segmentadas salvas em: {pasta_saida}/")
