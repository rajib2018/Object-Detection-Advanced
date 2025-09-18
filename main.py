import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
from ultralytics import YOLO
import tempfile
import os
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Object Detection & Inventory Counter",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E88E5;
    }
    .detection-stats {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load YOLO model with caching"""
    try:
        # Try to load YOLOv8n (nano) model - fastest and smallest
        model = YOLO('yolov8n.pt')
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def detect_objects(image, model, confidence_threshold=0.5):
    """Perform object detection on the image"""
    try:
        # Run inference
        results = model(image, conf=confidence_threshold)
        
        # Extract detection data
        detections = []
        annotated_image = image.copy()
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = model.names[class_id]
                    
                    detections.append({
                        'class': class_name,
                        'confidence': confidence,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    })
                    
                    # Draw bounding box and label
                    cv2.rectangle(annotated_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    label = f"{class_name}: {confidence:.2f}"
                    cv2.putText(annotated_image, label, (int(x1), int(y1)-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return detections, annotated_image
    
    except Exception as e:
        st.error(f"Error during detection: {str(e)}")
        return [], image

def count_objects(detections):
    """Count objects by class"""
    if not detections:
        return {}
    
    class_names = [det['class'] for det in detections]
    return dict(Counter(class_names))

def create_inventory_chart(object_counts):
    """Create a bar chart for inventory counts"""
    if not object_counts:
        return None
    
    df = pd.DataFrame(list(object_counts.items()), columns=['Object', 'Count'])
    fig = px.bar(df, x='Object', y='Count', 
                 title='Object Inventory Count',
                 color='Count',
                 color_continuous_scale='Blues')
    fig.update_layout(height=400, showlegend=False)
    return fig

def create_confidence_chart(detections):
    """Create a histogram of detection confidences"""
    if not detections:
        return None
    
    confidences = [det['confidence'] for det in detections]
    fig = px.histogram(x=confidences, nbins=20, 
                      title='Detection Confidence Distribution',
                      labels={'x': 'Confidence Score', 'y': 'Count'})
    fig.update_layout(height=300)
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Object Detection & Inventory Counter</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    This app uses **YOLOv8** computer vision model to detect objects in images and videos, 
    providing real-time inventory counting and analysis.
    """)
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Model loading
    model = load_model()
    if model is None:
        st.error("Failed to load the YOLO model. Please check your internet connection.")
        st.stop()
    
    # Confidence threshold
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold", 
        min_value=0.1, 
        max_value=1.0, 
        value=0.5, 
        step=0.05,
        help="Minimum confidence score for detections"
    )
    
    # Input type selection
    input_type = st.sidebar.selectbox(
        "Select Input Type",
        ["Image Upload", "Video Upload", "Webcam (Live)"]
    )
    
    # Class filter
    all_classes = list(model.names.values()) if model else []
    selected_classes = st.sidebar.multiselect(
        "Filter Object Classes",
        options=all_classes,
        default=all_classes,
        help="Select which object classes to detect"
    )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if input_type == "Image Upload":
            st.subheader("📷 Image Object Detection")
            
            uploaded_file = st.file_uploader(
                "Choose an image file", 
                type=['png', 'jpg', 'jpeg'],
                help="Upload an image for object detection"
            )
            
            if uploaded_file is not None:
                # Load and display original image
                image = Image.open(uploaded_file)
                image_np = np.array(image)
                
                st.markdown("### Original Image")
                st.image(image, use_column_width=True)
                
                # Process image
                with st.spinner("Detecting objects..."):
                    detections, annotated_image = detect_objects(
                        image_np, model, confidence_threshold
                    )
                
                # Filter detections by selected classes
                if selected_classes:
                    detections = [d for d in detections if d['class'] in selected_classes]
                
                # Display results
                if detections:
                    st.markdown("### Detection Results")
                    annotated_pil = Image.fromarray(annotated_image)
                    st.image(annotated_pil, use_column_width=True)
                    
                    # Object counts
                    object_counts = count_objects(detections)
                    
                    with col2:
                        st.markdown("### 📊 Inventory Summary")
                        
                        # Display metrics
                        total_objects = sum(object_counts.values())
                        unique_classes = len(object_counts)
                        avg_confidence = np.mean([d['confidence'] for d in detections])
                        
                        st.markdown(f"""
                        <div class="detection-stats">
                            <h4>Detection Statistics</h4>
                            <p><strong>Total Objects:</strong> {total_objects}</p>
                            <p><strong>Unique Classes:</strong> {unique_classes}</p>
                            <p><strong>Avg Confidence:</strong> {avg_confidence:.2f}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Object count table
                        if object_counts:
                            st.markdown("#### Object Counts")
                            count_df = pd.DataFrame(
                                list(object_counts.items()), 
                                columns=['Object', 'Count']
                            ).sort_values('Count', ascending=False)
                            st.dataframe(count_df, use_container_width=True)
                    
                    # Charts
                    st.markdown("### 📈 Analysis Charts")
                    chart_col1, chart_col2 = st.columns(2)
                    
                    with chart_col1:
                        inventory_chart = create_inventory_chart(object_counts)
                        if inventory_chart:
                            st.plotly_chart(inventory_chart, use_container_width=True)
                    
                    with chart_col2:
                        confidence_chart = create_confidence_chart(detections)
                        if confidence_chart:
                            st.plotly_chart(confidence_chart, use_container_width=True)
                    
                    # Detailed detection table
                    st.markdown("### 📋 Detailed Detections")
                    detection_df = pd.DataFrame(detections)
                    detection_df['confidence'] = detection_df['confidence'].round(3)
                    st.dataframe(detection_df, use_container_width=True)
                    
                    # Export functionality
                    st.markdown("### 💾 Export Results")
                    csv_data = detection_df.to_csv(index=False)
                    st.download_button(
                        label="Download Detection Results (CSV)",
                        data=csv_data,
                        file_name="detection_results.csv",
                        mime="text/csv"
                    )
                
                else:
                    st.warning("No objects detected with the current confidence threshold.")
        
        elif input_type == "Video Upload":
            st.subheader("🎥 Video Object Detection")
            st.info("Video processing feature coming soon! This would process video frames and track objects over time.")
            
        else:  # Webcam
            st.subheader("📹 Live Webcam Detection")
            st.info("Live webcam feature coming soon! This would provide real-time object detection.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **About this app:**
    - Built with Streamlit and YOLOv8
    - Supports 80+ object classes from COCO dataset
    - Real-time inventory counting and analysis
    - Exportable results in CSV format
    
    **Model:** YOLOv8n (Nano) - Optimized for speed and efficiency
    """)

if __name__ == "__main__":
    main()
