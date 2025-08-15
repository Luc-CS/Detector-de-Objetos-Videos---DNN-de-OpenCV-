import cv2

# Rutas absolutas para los archivos del modelo
# Reemplaza 'C:\ruta\completa\' con la ruta que copiaste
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
# La siguiente línea ahora usará las rutas absolutas
net = cv2.dnn.readNetFromCaffe(prototxt, model)

# Leer la imagen
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\animales-image.jpg")
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image1.jpg")
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image2.jpg")
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image.jpg")
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image3.jpg")
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image4.jpg")
#image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image5.jpg")
image = cv2.imread(r"C:\cositas mias\Repositorios\Detector-de-Objetos-Videos---DNN-de-OpenCV-\Image-Videos\image6.jpg")
height, width, _ = image.shape
imagen_redimensionada = cv2.resize(image, (300,300))

#blob
blob = cv2.dnn.blobFromImage(imagen_redimensionada, 0.007843,(300,300),(127.5,127.5,127.5))
print("blod.shape:",blob.shape)
#Detecciones y predicciones
net.setInput(blob) #establecer como blob como entrada en la red
detections = net.forward() #para que la red conecte 

for detection in detections[0][0]:
    print(detection)

    if detection[2] > 0.45:
        label = classes[detection[1]]
        print("label", label)
        box = detection[3:7] * [width,height,width,height]
        x_start, y_start, x_end, y_end = int(box[0]),int(box[1]), int(box[2]), int(box[3])

        cv2.rectangle(image, (x_start, y_start), (x_end, y_end), (0,255,0),2)
        cv2.putText(image, "Conf: {:.2f}".format(detection[2] *100), (x_start, y_start -5),1,1.2, (255,0,0),2)
        cv2.putText(image, label, (x_start, y_start - 25),1,1.2, (255,0,0),2)

    
    

#Redimensionar imagen - Prueba

max_ancho_mostrar = 800
if width > max_ancho_mostrar:
    proporcion = max_ancho_mostrar / width
    nuevo_alto = int(height * proporcion)
    imagen_mostrada = cv2.resize(image, (max_ancho_mostrar, nuevo_alto))
else:
    imagen_mostrada = image

#configuracion salida
cv2.imshow("Image", imagen_mostrada)
cv2.waitKey(0)
cv2.destroyAllWindows()

