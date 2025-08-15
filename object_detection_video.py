import cv2

# Rutas absolutas para los archivos del modelo
prototxt = r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\model\MobileNetSSD_deploy.prototxt.txt"
model = r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\model\MobileNetSSD_deploy.caffemodel"

# Clases Labels
classes = {0:"Background", 1:"aeroplane", 2:"bicycle",
           3:"bird", 4:"boat", 5:"bottle", 6:"bus",
           7:"car", 8:"cat", 9:"chair", 10:"cow",
           11:"diningtable", 12:"dog", 13:"horse",
           14:"motorbike", 15:"person", 16:"pottedplant",
           17:"sheep", 18:"sofa", 19:"train",20:"tvmonitor"}

# Cargar el modelo
net = cv2.dnn.readNetFromCaffe(prototxt, model)

# visualizacion de video de entrada - Proceso
cap = cv2.VideoCapture(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\El ruido - Calle.mp4")
#cap = cv2.VideoCapture(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\Gente caminando.mp4")
# Obtener los fotogramas por segundo (FPS) del video original
fps = cap.get(cv2.CAP_PROP_FPS)
# Calcular el delay necesario para que la reproducción sea a la velocidad original o cercana (Ojala funcione)
delay = int(1000 / fps)

while True:
    ret, frame = cap.read()
    if ret == False:
        break

    height, width, _ = frame.shape
    frame_resized = cv2.resize(frame, (300, 300))

    # crear blob
    blob = cv2.dnn.blobFromImage(frame_resized, 0.007843, (300, 300), (127.5, 127.5, 127.5))

    # detecciones y predicciones
    net.setInput(blob)
    detections = net.forward()

    for detection in detections[0][0]:
        #print(detection)

        if detection[2] > 0.45:
            label = classes[int(detection[1])]
            #print("label", label)
            box = detection[3:7] * [width, height, width, height]
            x_start, y_start, x_end, y_end = int(box[0]), int(box[1]), int(box[2]), int(box[3])

            cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)
            cv2.putText(frame, "Conf: {:.2f}".format(detection[2] * 100), (x_start, y_start - 5), 1, 1.2, (255, 0, 0), 2)
            cv2.putText(frame, label, (x_start, y_start - 25), 1, 1.5, (0, 255, 255), 2)

    cv2.imshow("Frame", frame)
    # Usa el delay calculado para que el video se reproduzca a su velocidad original
    if cv2.waitKey(delay) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()