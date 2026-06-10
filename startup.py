import openwakeword
from openwakeword.model import Model
import pyaudio
import numpy as np

class WakeWord:
    def __init__(self, model_path="model/path/model.name"):
        # Dosya yolu nesne oluşturulurken parametre olarak alınır
        self.model_path = model_path
        
        # Modeli başlat 
        self.oww_model = Model(wakeword_models=[self.model_path], inference_framework="onnx")
        self.model_name = list(self.oww_model.models.keys())[0]
        
        # PyAudio mikrofon ayarları
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000
        self.CHUNK = 1280  # openWakeWord için ideal tampon boyutu
        
        # PyAudio nesnesi
        self.audio = pyaudio.PyAudio()

    def listen_wakeword(self):
        """Uyandırma kelimesini dinler. Duyduğunda True döndürerek döngüyü kırar."""
        mic_stream = self.audio.open(
            format=self.FORMAT, 
            channels=self.CHANNELS,
            rate=self.RATE, 
            input=True,
            frames_per_buffer=self.CHUNK
        )
        
        
        try:
            while True:
                # Mikrofondan veriyi oku
                audio_data = mic_stream.read(self.CHUNK, exception_on_overflow=False)
                audio_frame = np.frombuffer(audio_data, dtype=np.int16)
                
                # Tahmin al
                prediction = self.oww_model.predict(audio_frame)
                score = float(prediction[self.model_name]) #type: ignore 
                
                # Eşik değeri (Testlerinize göre 0.5 ile 0.8 arası değiştirebilirsiniz)
                if score > 0.7:
                    # Kelime duyulduğunda döngüyü bitir ve işlemi dışarı aktar
                    return True 
                    
        except KeyboardInterrupt:
            return False
            
        finally:
            # İşlem bittiğinde (kelime duyulduğunda veya hata çıktığında) kaynakları temizle
            mic_stream.stop_stream()
            mic_stream.close()

    def cleanup(self):
        """Program tamamen kapanırken PyAudio'yu sonlandırır."""
        self.audio.terminate()