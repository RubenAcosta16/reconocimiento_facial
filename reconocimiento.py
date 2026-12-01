from pathlib import Path
import cv2
import face_recognition
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CARPETA_CARAS = BASE_DIR / "caras_conocidas"

INDICE_CAMARA = 0
TOLERANCIA = 0.55 


def cargar_rostros_conocidos(carpeta: Path):
    codificaciones = []
    nombres = []

    if not carpeta.exists():
        carpeta.mkdir(parents=True, exist_ok=True)
        print(f"Se creó '{carpeta}'. Agrega subcarpetas con fotos antes de ejecutar.")
        return codificaciones, nombres

    for persona_dir in sorted(carpeta.iterdir()):
        if not persona_dir.is_dir():
            continue

        for ruta_img in sorted(persona_dir.iterdir()):
            if ruta_img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            imagen = face_recognition.load_image_file(str(ruta_img))
            encodings = face_recognition.face_encodings(imagen)

            if encodings:
                codificaciones.append(encodings[0])
                nombres.append(persona_dir.name)
            else:
                print(f"Aviso: no se detectó rostro en {ruta_img.name}")

    return codificaciones, nombres


def main():
    codificaciones_conocidas, nombres_conocidos = cargar_rostros_conocidos(CARPETA_CARAS)
    print(f"Rostros cargados: {len(codificaciones_conocidas)}")

    camara = cv2.VideoCapture(INDICE_CAMARA, cv2.CAP_V4L2)
    if not camara.isOpened():
        camara = cv2.VideoCapture(INDICE_CAMARA)

    if not camara.isOpened():
        print("Error: no se pudo abrir la cámara.")
        return

    print("Presiona 'q' en la ventana de video para salir.")

    while True:
        ret, frame = camara.read()
        if not ret:
            print("Error al leer fotograma de la cámara.")
            break

        frame_pequeno = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_pequeno = cv2.cvtColor(frame_pequeno, cv2.COLOR_BGR2RGB)

        ubicaciones = face_recognition.face_locations(rgb_pequeno)
        encodings_actuales = face_recognition.face_encodings(rgb_pequeno, ubicaciones)

        for (top, right, bottom, left), encoding in zip(ubicaciones, encodings_actuales):
            nombre = "Desconocido"

            if codificaciones_conocidas:
                distancias = face_recognition.face_distance(codificaciones_conocidas, encoding)
                mejor_idx = int(np.argmin(distancias))
                if distancias[mejor_idx] <= TOLERANCIA:
                    nombre = nombres_conocidos[mejor_idx]

            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 200, 0), 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), (0, 200, 0), cv2.FILLED)
            cv2.putText(
                frame,
                nombre,
                (left + 6, bottom - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        cv2.imshow("Reconocimiento Facial", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()