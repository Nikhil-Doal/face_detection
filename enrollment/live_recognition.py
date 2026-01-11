import cv2
import numpy as np
import json
import os
import time
from pathlib import Path
from insightface.app import FaceAnalysis

class LiveFaceRecognition:
    def __init__(self, embeddings_dir="output", similarity_threshold=0.5):
        """
        Initialize the live face recognition system
        
        Args:
            embeddings_dir: Directory containing JSON embedding files
            similarity_threshold: Minimum cosine similarity for face match (0-1)
        """
        self.embeddings_dir = embeddings_dir
        self.similarity_threshold = similarity_threshold
        self.known_faces = {}
        
        # Initialize FaceAnalysis with optimizations
        print("Initializing face detection model...")
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )
        self.app.prepare(ctx_id=0, det_size=(320, 320))  # Reduced from 640 for speed
        
        # Load known face embeddings
        self.load_embeddings()
        
        # Performance tracking
        self.fps_history = []
        self.max_fps_samples = 30
        
    def load_embeddings(self):
        """Load all face embeddings from JSON files"""
        print(f"Loading embeddings from {self.embeddings_dir}...")
        
        if not os.path.exists(self.embeddings_dir):
            print(f"Warning: {self.embeddings_dir} directory not found!")
            return
        
        json_files = list(Path(self.embeddings_dir).glob("*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                person_id = data["id"]
                self.known_faces[person_id] = {
                    "name": data["name"],
                    "relationship": data["relationship"],
                    "embedding": np.array(data["embedding"], dtype=np.float32)
                }
                
                print(f"Loaded: {data['name']} ({data['relationship']})")
                
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
        
        print(f"Total faces loaded: {len(self.known_faces)}")
    
    def cosine_similarity(self, emb1, emb2):
        """Calculate cosine similarity between two embeddings"""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def recognize_face(self, face_embedding):
        """
        Find the best match for a face embedding
        
        Returns:
            tuple: (name, relationship, similarity_score) or (None, None, 0)
        """
        if len(self.known_faces) == 0:
            return None, None, 0
        
        best_match = None
        best_similarity = 0
        
        for person_id, person_data in self.known_faces.items():
            similarity = self.cosine_similarity(face_embedding, person_data["embedding"])
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = person_data
        
        if best_similarity >= self.similarity_threshold:
            return best_match["name"], best_match["relationship"], best_similarity
        else:
            return "Unknown", "Unknown", best_similarity
    
    def draw_face_box(self, frame, face, name, relationship, similarity):
        """Draw bounding box and information on the frame"""
        # Get face bounding box
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox
        
        # Choose color based on recognition
        if name == "Unknown":
            color = (0, 0, 255)  # Red for unknown
        else:
            color = (0, 255, 0)  # Green for known
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare text
        text_name = f"{name}"
        text_relation = f"{relationship}"
        text_confidence = f"{similarity:.2%}"
        
        # Calculate text background size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # Get text sizes
        (w1, h1), _ = cv2.getTextSize(text_name, font, font_scale, thickness)
        (w2, h2), _ = cv2.getTextSize(text_relation, font, font_scale, thickness)
        (w3, h3), _ = cv2.getTextSize(text_confidence, font, font_scale, thickness)
        
        max_width = max(w1, w2, w3)
        total_height = h1 + h2 + h3 + 30
        
        # Draw background rectangle for text
        bg_y1 = max(0, y1 - total_height - 10)
        bg_y2 = y1
        bg_x1 = x1
        bg_x2 = x1 + max_width + 20
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw text
        y_offset = bg_y1 + h1 + 5
        cv2.putText(frame, text_name, (x1 + 5, y_offset), 
                   font, font_scale, (255, 255, 255), thickness)
        
        y_offset += h2 + 10
        cv2.putText(frame, text_relation, (x1 + 5, y_offset), 
                   font, font_scale, (200, 200, 200), thickness)
        
        y_offset += h3 + 10
        cv2.putText(frame, text_confidence, (x1 + 5, y_offset), 
                   font, font_scale, (150, 150, 150), thickness)
    
    def calculate_fps(self, frame_time):
        """Calculate and return average FPS"""
        if frame_time > 0:
            fps = 1.0 / frame_time
            self.fps_history.append(fps)
            
            if len(self.fps_history) > self.max_fps_samples:
                self.fps_history.pop(0)
            
            return np.mean(self.fps_history)
        return 0
    
    def run(self, camera_index=0, display_fps=True):
        """
        Run the live face recognition system
        
        Args:
            camera_index: Camera device index (0 for default webcam)
            display_fps: Whether to display FPS counter
        """
        # Open webcam
        cap = cv2.VideoCapture(camera_index)
        
        # Set camera properties for lower latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Try to set resolution (may not work on all cameras)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("\n" + "="*50)
        print("Live Face Recognition Started")
        print("="*50)
        print("Press 'q' to quit")
        print("Press 'r' to reload embeddings")
        print("="*50 + "\n")
        
        frame_count = 0
        skip_frames = 2  # Process every 3rd frame for speed
        last_faces = []  # Store last detection results
        
        while True:
            start_time = time.time()
            
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Only process every nth frame
            if frame_count % skip_frames == 0:
                # Convert BGR to RGB for face detection
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                faces = self.app.get(rgb_frame)
                last_faces = faces  # Store for skipped frames
            else:
                faces = last_faces  # Use previous detection
            
            frame_count += 1
            
            # Process each detected face
            for face in faces:
                # Get embedding
                embedding = face.embedding.astype(np.float32)
                embedding /= np.linalg.norm(embedding)
                
                # Recognize face
                name, relationship, similarity = self.recognize_face(embedding)
                
                # Draw bounding box and info
                self.draw_face_box(frame, face, name, relationship, similarity)
            
            # Calculate and display FPS
            if display_fps:
                frame_time = time.time() - start_time
                fps = self.calculate_fps(frame_time)
                
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                cv2.putText(frame, f"Faces: {len(faces)}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display the frame
            cv2.imshow('Live Face Recognition', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('r'):
                print("\nReloading embeddings...")
                self.known_faces = {}
                self.load_embeddings()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Application closed")


if __name__ == "__main__":
    # Configuration
    EMBEDDINGS_DIR = "enrollment/output"  # Directory with JSON embedding files
    SIMILARITY_THRESHOLD = 0.3  # Adjust for stricter/looser matching (0.4-0.6 recommended)
    CAMERA_INDEX = 0  # 0 for default webcam, change if you have multiple cameras
    
    # Create and run the recognition system
    recognizer = LiveFaceRecognition(
        embeddings_dir=EMBEDDINGS_DIR,
        similarity_threshold=SIMILARITY_THRESHOLD
    )
    
    recognizer.run(camera_index=CAMERA_INDEX, display_fps=True)