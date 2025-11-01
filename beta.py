"""
Modal Video Generation Backend - With IP-Adapter & InstantID Integration
Supports: Style consistency (IP-Adapter) + Character consistency (InstantID)
"""
import modal
import json
import base64
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import sqlite3




# Define plan limits


# Define plan limits
PLAN_LIMITS = {
    "free": 25,
    "starter": 15,      # max 5 videos per month
    "pro": 50,      # max 20 videos per month
    "elite": 100
}

# Initialize DB if not exists






# Create Modal app
app = modal.App("beta")

# ============================================================================
# VOLUME SETUP FOR INSTANTID
# ============================================================================
VOLUME_NAME = "intantid-insightface-models-fixed"
MODEL_ROOT = Path("/models/insightface")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

db_volume = modal.Volume.from_name("video-quota-database", create_if_missing=True)
DB_VOLUME_PATH = Path("/data")

# Volume for storing generated videos/audio
output_volume = modal.Volume.from_name("video-generation-outputs", create_if_missing=True)
OUTPUT_VOLUME_PATH = Path("/outputs")
# ============================================================================
# IMAGE BUILD FUNCTIONS
# ============================================================================
def download_sdxl():
    import torch
    import numpy as np
    torch.set_default_dtype(torch.float16)
    from diffusers import StableDiffusionXLPipeline
    StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
    )

def download_models_to_volume():
    """
    Download InsightFace models and fix nested folder structure.
    Only runs once during image build.
    """
    from insightface.app import FaceAnalysis
    import os
    import shutil
    from pathlib import Path

    MODEL_ROOT = Path("/models/insightface")
    nested_dir = MODEL_ROOT / "models" / "antelopev2" / "antelopev2"
    target_dir = MODEL_ROOT / "models" / "antelopev2"
    
    print("Starting InsightFace model download and structure verification...")
    
    try:
        app_face = FaceAnalysis(
            name='antelopev2',
            root=str(MODEL_ROOT),
            providers=['CPUExecutionProvider']
        )
        app_face.prepare(ctx_id=0, det_size=(640, 640))
        print("InsightFace models prepared successfully (no fix needed).")
        return
    
    except AssertionError:
        print("Fixing nested folder structure...")
        
        if nested_dir.is_dir():
            print(f"Moving: {nested_dir} -> {target_dir}")
            target_dir.mkdir(parents=True, exist_ok=True)
            
            for item in os.listdir(nested_dir):
                src = nested_dir / item
                dst = target_dir / item
                shutil.move(src, dst)
            
            shutil.rmtree(nested_dir)
            print("Model structure fixed!")
        else:
            print(f"ERROR: Expected nested path '{nested_dir}' not found.")
            raise
    
    print("Verifying fixed structure...")
    app_face_fixed = FaceAnalysis(
        name='antelopev2',
        root=str(MODEL_ROOT),
        providers=['CPUExecutionProvider']
    )
    app_face_fixed.prepare(ctx_id=0, det_size=(640, 640))
    print("InsightFace models successfully cached in Volume!")

# ============================================================================
# API IMAGE (unchanged)
# ============================================================================
api_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("flask>=3.0.0", "flask-cors>=4.0.0", "werkzeug>=3.0.0")
    .pip_install("stripe")
)

# ============================================================================
# GPU IMAGE (UPDATED with InstantID + IP-Adapter dependencies)
# ============================================================================
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "ffmpeg", "libsm6", "libxext6", "git", "libgl1-mesa-glx",
        "libglib2.0-0",  # Required for InstantID
        "imagemagick",  # Required for MoviePy TextClip
        "fonts-liberation"  # Provides the Liberation-Sans-Bold font
    )
    .pip_install(
        # Core dependencies - install together with NumPy constraint LAST
        "torch==2.1.0",
        "torchvision==0.16.0",
        "torchaudio==2.1.0",
        "diffusers==0.24.0",
        "einops",
        "transformers==4.35.2",
        "accelerate==0.24.1",
        "huggingface_hub==0.19.4",
        "safetensors==0.4.0",
        "xformers",
        "moviepy",
        "pillow",
        "opencv-python-headless",
        "requests",
        "boto3",
        "tqdm",
        "google-generativeai",
        "nvidia-cuda-runtime-cu11",
        "onnxruntime-gpu==1.16.3",
        "insightface==0.7.3",

        "numpy==1.24.3",  # MUST be last to override any upgrades
    )
    # Install IP-Adapter
    .pip_install("git+https://github.com/tencent-ailab/IP-Adapter.git")
    # Clone InstantID repo
    .run_commands(
        "git clone https://github.com/instantX-research/InstantID.git /workspace/InstantID",
        "touch /workspace/InstantID/__init__.py",
    )
    # Set environment variables
    .env({
        "PYTHONPATH": "/workspace/InstantID:/workspace/IP-Adapter:/workspace",
        "ONNX_USE_PROVIDERS": "CUDAExecutionProvider,CPUExecutionProvider",
        "CUDA_VISIBLE_DEVICES": "0"
    })
    # Download SDXL
    .run_function(download_sdxl)
    # Download and fix InsightFace models
    .run_function(
        download_models_to_volume,
        volumes={MODEL_ROOT: volume},
        timeout=1800
    )
)

image = (
    modal.Image.debian_slim()
    # Assuming you updated this section to install the latest google-genai
    .pip_install(
        "google-auth",
        "google-genai" 
    )
    
)

# ============================================================================
# SHARED STATE
# ============================================================================
job_storage = modal.Dict.from_name("video-jobs", create_if_missing=True)

def update_job_status(job_id: str, step: int, progress: int, message: str):
    """Update job status in storage"""
    if job_id in job_storage:
        job_data = dict(job_storage[job_id])
        job_data.update({
            'status': 'processing',
            'step': step,
            'progress': progress,
            'message': message
        })
        job_storage[job_id] = job_data

# ============================================================================
# API LAYER (unchanged except config validation)
# ============================================================================

@app.function(
    image=gpu_image,
    timeout=60,
    secrets=[modal.Secret.from_name("custom-secret")],
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def generate_voice_preview(voice_id: str) -> Optional[bytes]:
    """Generate a short preview audio for a voice"""
    import boto3
    import os
    
    try:
        # Check if preview already exists in volume
        preview_path = OUTPUT_VOLUME_PATH / f"voice_preview_{voice_id}.mp3"
        
        if preview_path.exists():
            with open(preview_path, 'rb') as f:
                return f.read()
        
        # Generate new preview
        polly = boto3.client(
            'polly',
            region_name='us-east-1',
            aws_access_key_id=os.environ['ACCESS_KEY'],
            aws_secret_access_key=os.environ['SECRETACESS_KEY']
        )
        
        preview_text = "Hello! This is a preview of my voice. I can narrate your videos with clarity and emotion."
        
        audio_response = polly.synthesize_speech(
            Text=preview_text,
            VoiceId=voice_id,
            Engine="neural",
            OutputFormat="mp3"
        )
        
        audio_data = audio_response['AudioStream'].read()
        
        # Save to volume for future use
        with open(preview_path, 'wb') as f:
            f.write(audio_data)
        output_volume.commit()
        
        return audio_data
        
    except Exception as e:
        print(f"Voice preview error: {e}")
        return None


# ============================================================================
# CUSTOM MEDIA UPLOAD HANDLING
# ============================================================================
@app.function(
    image=api_image,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def save_custom_media(job_id: str, line_number: int, media_base64: str, media_type: str) -> bool:
    """Save user-uploaded custom media (image or video) for a specific line"""
    import base64
    
    try:
        media_bytes = base64.b64decode(media_base64)
        
        if media_type == 'image':
            media_path = OUTPUT_VOLUME_PATH / f"{job_id}_custom_image_{line_number}.png"
        elif media_type == 'video':
            media_path = OUTPUT_VOLUME_PATH / f"{job_id}_custom_video_{line_number}.mp4"
        else:
            return False
        
        with open(media_path, 'wb') as f:
            f.write(media_bytes)
        
        output_volume.commit()
        
        print(f"✅ Saved custom {media_type} for job {job_id}, line {line_number}")
        return True
        
    except Exception as e:
        print(f"Custom media save error: {e}")
        return False


@app.function(
    image=image,  # Use the VEO image you defined
    secrets=[modal.Secret.from_name("GOOGLE_APPLICATION_CREDENTIALS_JSON")],
    gpu="any",
    timeout=600,
)
def generate_veo_video(job_id: str, video_prompt: str, line_number: int, config) -> Optional[bytes]:
    """Generate animated video using Google VEO"""
    import time
    import os  # ADD THIS LINE
    import json  # ADD THIS LINE (if not already there)
    import base64
    from google import genai
    from google.oauth2 import service_account
    
    update_job_status(job_id, 3, 70, f'Generating animated clip {line_number}...')
    
    try:
        # Configure VEO client
        base64_json = os.environ.get('value')
        if not base64_json:
            raise EnvironmentError("Missing VEO credentials")
        
        credentials_info = json.loads(base64.b64decode(base64_json).decode('utf-8'))
        credentials = service_account.Credentials.from_service_account_info(
            credentials_info,
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        
        client = genai.Client(
            vertexai=True,
            project="342486159663",
            location="us-central1",
            credentials=credentials
        )
        
        if config.get('use_audio', 'False') == 'True':
            audio = True
        else:
            audio = False
            

        # Generate video
        config_dict = {
            "aspect_ratio": "9:16",
            "resolution": "720p",
            "durationSeconds": "4",
            'generateAudio': str(audio)
        }
        
        operation = client.models.generate_videos(
            model="veo-3.0-fast-generate-001",
            prompt=video_prompt,
            config=config_dict,
        )
        
        # Poll for completion
        while not operation.done:
            time.sleep(20)
            operation = client.operations.get(operation)
            print(f"Polling VEO for line {line_number}: {operation}")
        
        generated_video = operation.response.generated_videos[0]
        video_bytes = generated_video.video.video_bytes
        
        print(f"✅ VEO video generated for line {line_number}")
        return video_bytes
        
    except Exception as e:
        print(f"VEO generation error for line {line_number}: {e}")
        return None


@app.function(
    image=api_image,
    min_containers=0,
    secrets=[modal.Secret.from_name("custom-secret")],
    volumes={DB_VOLUME_PATH: db_volume,
             OUTPUT_VOLUME_PATH: output_volume
             }
)
@modal.concurrent(max_inputs=50)
@modal.wsgi_app()
def api():
    from flask import Flask, request, jsonify, Response
    from flask_cors import CORS
    import uuid
    import stripe
    import os
    stripe.api_key = os.environ["STRIPE_API_KEY"]

    web_app = Flask(__name__)
    CORS(web_app, origins="*", methods=['GET', 'POST', 'OPTIONS'])

    DB_PATH = "/data/video_quota.db"
    
    # Define plan limits
    PLAN_LIMITS = {
    "free": 25,
    "starter": 15,      # max 5 videos per month
    "pro": 50,      # max 20 videos per month
    "elite": 100
    }
    
    # Initialize database
    def init_db():
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS video_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_stripe_mapping (
                firebase_uid TEXT PRIMARY KEY,
                stripe_customer_id TEXT NOT NULL,
                email TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()
    
    def get_or_create_stripe_customer(firebase_uid: str, email: str) -> str:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT stripe_customer_id FROM user_stripe_mapping 
            WHERE firebase_uid = ?
        """, (firebase_uid,))
        
        result = cursor.fetchone()
        
        if result:
            conn.close()
            return result[0]
        
        try:
            customer = stripe.Customer.create(
                email=email,
                metadata={'firebase_uid': firebase_uid}
            )
            
            cursor.execute("""
                INSERT INTO user_stripe_mapping (firebase_uid, stripe_customer_id, email, created_at)
                VALUES (?, ?, ?, ?)
            """, (firebase_uid, customer.id, email, datetime.now().isoformat()))
            
            conn.commit()
            conn.close()
            db_volume.commit()
            
            print(f"Created new Stripe customer {customer.id} for Firebase UID {firebase_uid}")
            return customer.id
            
        except Exception as e:
            conn.close()
            print(f"Error creating Stripe customer: {e}")
            raise
    
    def get_stripe_customer_id(firebase_uid: str):
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT stripe_customer_id FROM user_stripe_mapping 
            WHERE firebase_uid = ?
        """, (firebase_uid,))
        
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else None
    
    def record_video(user_id: str, job_id: str):
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO video_records (user_id, job_id, created_at)
            VALUES (?, ?, ?)
        """, (user_id, job_id, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        db_volume.commit()
    
    def get_monthly_count(user_id: str) -> int:
        now = datetime.now()
        month_start = datetime(now.year, now.month, 1).isoformat()
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM video_records
            WHERE user_id = ? AND created_at >= ?
        """, (user_id, month_start))
        count = cursor.fetchone()[0]
        conn.close()
        return count
    
    def can_generate_video(user_id: str, plan: str) -> bool:
        count = get_monthly_count(user_id)
        limit = PLAN_LIMITS.get(plan, 0)
        return count < limit
    
    # Initialize database on startup
    init_db()


    def get_user_plan(firebase_uid: str) -> str:
        """
        Get user's plan from Stripe based on Firebase UID
        Always queries Stripe in real-time for up-to-date plan info
        """
        try:
            # Get Stripe customer ID from our mapping
            stripe_customer_id = get_stripe_customer_id(firebase_uid)
            
            if not stripe_customer_id:
                # User doesn't have a Stripe customer yet = free plan
                print(f"No Stripe customer found for Firebase UID {firebase_uid}, defaulting to free")
                return "free"
            
            # Query Stripe for active subscriptions
            subs = stripe.Subscription.list(
                customer=stripe_customer_id, 
                status='active',
                limit=1
            )
            
            if not subs.data:
                # No active subscription = free plan
                return "free"
            
            # Get the price ID from the subscription
            sub = subs.data[0]
            price_id = sub.items.data[0].price.id
            
            # Map price IDs to plan names
            # REPLACE THESE WITH YOUR ACTUAL STRIPE PRICE IDs
            if price_id == "price_1SFheb0NDi1IDQyQb53Hatyt":
                return "starter"
            elif price_id == "price_1SFhex0NDi1IDQyQufmfPDzG":
                return "pro"
            elif price_id == "price_1SFhf90NDi1IDQyQyylfks7M":
                return "elite"
            else:
                return "free"
                
        except Exception as e:
            print(f"Stripe plan fetch error for Firebase UID {firebase_uid}: {e}")
            return "free"  # Default to free on error


    @web_app.route('/health', methods=['GET'])
    def health_check():
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'service': 'api-layer'
        })
    
    @web_app.route('/api/voice-preview/<voice_id>', methods=['GET'])
    def get_voice_preview(voice_id):
        from flask import jsonify
        """Get voice preview audio"""
        try:
            audio_data = generate_voice_preview.remote(voice_id)
            
            if not audio_data:
                return jsonify({'error': 'Failed to generate preview'}), 500
            
            return Response(
                audio_data,
                mimetype='audio/mp3',
                headers={
                    'Content-Disposition': f'inline; filename=voice_preview_{voice_id}.mp3',
                    'Cache-Control': 'public, max-age=604800'  # Cache for 1 week
                }
            )
        except Exception as e:
            return jsonify({'error': str(e)}), 500


    @web_app.route('/api/upload-custom-media', methods=['POST'])
    def upload_custom_media():
        from flask import jsonify
        """Upload custom media for a specific line"""
        try:
            data = request.json
            job_id = data.get('job_id')
            line_number = data.get('line_number')
            media_base64 = data.get('media_base64')
            media_type = data.get('media_type')  # 'image' or 'video'
            
            if not all([job_id, line_number, media_base64, media_type]):
                return jsonify({'error': 'Missing required fields'}), 400
            
            success = save_custom_media.remote(job_id, line_number, media_base64, media_type)
            
            if success:
                return jsonify({'status': 'success', 'message': 'Media uploaded'})
            else:
                return jsonify({'error': 'Failed to save media'}), 500
                
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @web_app.route('/api/generate', methods=['POST'])
    def start_generation():
        try:
            data = request.json
            
            topic = data.get('topic')
            gemini_key = data.get('gemini_api_key')
            firebase_uid = data.get('firebase_uid')
            firebase_email = data.get('firebase_email')
            
            if not topic:
                return jsonify({'error': 'Topic is required'}), 400
            if not firebase_uid:
                return jsonify({'error': 'User authentication required'}), 401
            
            

            user_id = firebase_uid  # or your internal user ID
            get_or_create_stripe_customer(firebase_uid, firebase_email)
            plan = get_user_plan(user_id)

            if not can_generate_video(user_id, plan):
                monthly_count = get_monthly_count(user_id)
                limit = PLAN_LIMITS.get(plan, 0)
                return jsonify({
                    "error": f"Monthly video limit reached for {plan} plan ({monthly_count}/{limit})",
                    "plan": plan,
                    "used": monthly_count,
                    "limit": limit
                }), 403
            
            config = {
                'style': data.get('style', 'Epic, hyperrealistic illustration'),
                'tts_voice': data.get('tts_voice', 'Aditi'),
                'image_steps': data.get('image_steps', 35),
                'guidance_scale': data.get('guidance_scale', 9.0),
                'target_duration': data.get('target_duration', 60),
                'interactive_edit': data.get('interactive_edit', False),
                'subtitles_enabled': data.get('subtitles_enabled', True),
                # NEW: Consistency options
                'use_style_consistency': data.get('use_style_consistency', False),
                'use_character_consistency': data.get('use_character_consistency', False),
                'reference_image_base64': data.get('reference_image_base64', None),
                # NEW: Control scales
                'style_strength': data.get('style_strength', 0.4),  # Loose by default
                'character_strength': data.get('character_strength', 0.85),  # Tight by default
                'character_pose_strength': data.get('character_pose_strength', 0.8),
                'use_animated_clips': data.get('use_animated_clips', False),
                'num_animated_clips': data.get('num_animated_clips', 0),
                'use_audio': data.get('use_audio', False)
            }

            job_id = str(uuid.uuid4())
            
            job_data = {
                'status': 'queued',
                'step': 0,
                'progress': 0,
                'message': 'Job queued for processing...',
                'error': None,
                'created_at': datetime.now().isoformat(),
                'files': {},
                'config': config
            }
            job_storage[job_id] = job_data
            
            process_video_generation.spawn(job_id, topic, config)

            record_video(user_id, job_id)

            
            return jsonify({
                'job_id': job_id,
                'status': 'queued',
                'message': 'Video generation started'
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @web_app.route('/api/status/<job_id>', methods=['GET'])
    def get_job_status(job_id):
        try:
            if job_id not in job_storage:
                return jsonify({'error': 'Job not found'}), 404
            return jsonify(dict(job_storage[job_id]))
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @web_app.route('/api/script/<job_id>', methods=['GET'])
    def get_script(job_id):
        try:
            if job_id not in job_storage:
                return jsonify({'error': 'Job not found'}), 404
            
            job_data = job_storage[job_id]
            script_data = job_data.get('script_data')
            
            if not script_data:
                return jsonify({'error': 'Script not found'}), 404
            
            return jsonify(script_data)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @web_app.route('/api/download/<job_id>/<file_type>', methods=['GET'])
    def download_file(job_id, file_type):
        import time
        
        try:
            # Don't require job to be in job_storage - just check volume
            output_volume.reload()
            
            if file_type == 'video':
                video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"

                print(f"🔍 Download request: {job_id}/video")
                print(f"   Path: {video_path}")
                print(f"   Exists: {video_path.exists()}")

                if not video_path.exists():
                    # 🕐 Retry loop (Option 1)
                    for _ in range(5):
                        time.sleep(2)
                        if video_path.exists():
                            print(f"   ✅ File appeared after retry")
                            break

                    if not video_path.exists():
                        return jsonify({
                            'error': 'Video not found',
                            'job_id': job_id,
                            'hint': 'Video may still be processing or generation failed'
                        }), 404
                
                with open(video_path, 'rb') as f:
                    video_bytes = f.read()
                
                print(f"   ✅ Serving {len(video_bytes) / (1024*1024):.2f} MB")
                
                return Response(
                    video_bytes,
                    mimetype='video/mp4',
                    headers={'Content-Disposition': 'attachment; filename=video.mp4'}
                )
                
            elif file_type == 'audio':
                audio_path = OUTPUT_VOLUME_PATH / f"{job_id}_audio.mp3"
                
                if not audio_path.exists():
                    return jsonify({'error': 'Audio not found'}), 404
                
                with open(audio_path, 'rb') as f:
                    audio_bytes = f.read()
                
                return Response(
                    audio_bytes,
                    mimetype='audio/mp3',
                    headers={'Content-Disposition': 'attachment; filename=audio.mp3'}
                )
            else:
                return jsonify({'error': f'{file_type} not supported'}), 400
                
        except Exception as e:
            print(f"Download error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': str(e)}), 500
    
    @web_app.route('/api/script/<job_id>', methods=['POST'])
    def update_script(job_id):
        try:
            if job_id not in job_storage:
                return jsonify({'error': 'Job not found'}), 404
            
            updated_script = request.json
            
            job_data = dict(job_storage[job_id])
            job_data['script_data'] = updated_script
            job_storage[job_id] = job_data
            
            config = job_data.get('config', {})
            continue_video_generation.spawn(job_id, updated_script, config)
            
            return jsonify({'status': 'success', 'message': 'Script updated, continuing generation'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
        
    @web_app.route('/api/user/quota', methods=['POST'])
    def get_user_quota():
        """Get user's current quota usage"""
        try:
            data = request.json
            firebase_uid = data.get('firebase_uid')
            
            if not firebase_uid:
                return jsonify({'error': 'Authentication required'}), 401
            
            plan = get_user_plan(firebase_uid)
            used = get_monthly_count(firebase_uid)
            limit = PLAN_LIMITS.get(plan, 0)
            remaining = max(0, limit - used)
            
            return jsonify({
                'plan': plan,
                'used': used,
                'limit': limit,
                'remaining': remaining,
                'percentage': int((used / limit * 100)) if limit > 0 else 0
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
        
    @web_app.route('/api/create-checkout-session', methods=['POST'])
    def create_checkout_session():
        """Create a Stripe checkout session with existing customer"""
        try:
            data = request.json
            firebase_uid = data.get('firebase_uid')
            firebase_email = data.get('firebase_email')
            plan = data.get('plan')  # 'pro' or 'enterprise'
            
            if not firebase_uid or not firebase_email:
                return jsonify({'error': 'Authentication required'}), 401
            
            if plan not in ['pro', 'enterprise']:
                return jsonify({'error': 'Invalid plan'}), 400
            
            # Get or create Stripe customer
            stripe_customer_id = get_or_create_stripe_customer(firebase_uid, firebase_email)
            
            # REPLACE THESE WITH YOUR ACTUAL STRIPE PRICE IDs FROM DASHBOARD
            price_ids = {
                'pro': 'price_1234567890abcdef',      # Your Pro plan price ID
                'enterprise': 'price_0987654321fedcba'  # Your Enterprise plan price ID
            }
            
            # Create checkout session
            checkout_session = stripe.checkout.Session.create(
                customer=stripe_customer_id,  # CRITICAL: Links to existing customer
                payment_method_types=['card'],
                line_items=[{
                    'price': price_ids[plan],
                    'quantity': 1,
                }],
                mode='subscription',
                success_url = 'https://ai-video-generator-4650d.web.app/success?session_id={CHECKOUT_SESSION_ID}',
                cancel_url='https://ai-video-generator-4650d.web.app/subscribe',
                # Optional: prefill email
                customer_update={
                    'address': 'auto',
                },
            )
            
            return jsonify({
                'checkout_url': checkout_session.url,
                'session_id': checkout_session.id
            })
            
        except Exception as e:
            print(f"Checkout session error: {e}")
            return jsonify({'error': str(e)}), 500


    @web_app.route('/api/create-customer-portal-session', methods=['POST'])
    def create_customer_portal_session():
        """Create portal session for managing subscription"""
        try:
            data = request.json
            firebase_uid = data.get('firebase_uid')
            
            if not firebase_uid:
                return jsonify({'error': 'Authentication required'}), 401
            
            stripe_customer_id = get_stripe_customer_id(firebase_uid)
            
            if not stripe_customer_id:
                return jsonify({'error': 'No customer found'}), 404
            
            # Create portal session
            portal_session = stripe.billing_portal.Session.create(
                customer=stripe_customer_id,
                return_url='https://yourdomain.com/account',
            )
            
            return jsonify({
                'portal_url': portal_session.url
            })
            
        except Exception as e:
            print(f"Portal session error: {e}")
            return jsonify({'error': str(e)}), 500


    @web_app.route('/api/stripe-webhook', methods=['POST'])
    def stripe_webhook():
        """Handle Stripe webhooks for subscription events"""
        import os
        
        payload = request.data
        sig_header = request.headers.get('Stripe-Signature')
        webhook_secret = os.environ.get('STRIPE_WEBHOOK_SECRET')  # Add to Modal secrets
        
        try:
            event = stripe.Webhook.construct_event(
                payload, sig_header, webhook_secret
            )
        except ValueError:
            return jsonify({'error': 'Invalid payload'}), 400
        except stripe.error.SignatureVerificationError:
            return jsonify({'error': 'Invalid signature'}), 400
        
        # Handle the event
        if event['type'] == 'checkout.session.completed':
            session = event['data']['object']
            # Subscription is now active
            print(f"Checkout completed for customer: {session.get('customer')}")
            
        elif event['type'] == 'customer.subscription.deleted':
            subscription = event['data']['object']
            # Subscription cancelled - user goes back to free
            print(f"Subscription cancelled: {subscription.get('customer')}")
            
        elif event['type'] == 'customer.subscription.updated':
            subscription = event['data']['object']
            # Plan changed or updated
            print(f"Subscription updated: {subscription.get('customer')}")
        
        return jsonify({'status': 'success'})

    return web_app

# ============================================================================
# STEP 1: Script Generation (unchanged)
# ============================================================================
@app.function(
    image=gpu_image,
    secrets=[modal.Secret.from_name("video-gen-secrets")],
    timeout=300,
)
def generate_script(job_id: str, topic: str, config: Dict) -> List[Dict]:
    """Generate script using Gemini API"""
    import google.generativeai as genai
    import os
    import re
    
    update_job_status(job_id, 1, 10, 'Generating script with AI...')
    
    try:
        genai.configure(api_key=os.environ['GEMINI_API_KEY'])
        
        style = config.get('style', 'Epic, hyperrealistic illustration')
        target_duration = config.get('target_duration', 45)
        max_images = target_duration // 5  # Total number of lines
        words = (target_duration / 60) * 140
        
        def calculate_animated_indices(total_lines: int, num_clips: int) -> List[int]:
            """
            Calculate which line numbers should be animated.
            Line 1 is always animated, then evenly space the rest.
            
            Examples:
            - 6 lines, 3 clips → [1, 3, 5]
            - 8 lines, 3 clips → [1, 4, 7]
            - 10 lines, 4 clips → [1, 4, 7, 10]
            """
            if num_clips <= 0 or total_lines == 0:
                return []
            
            num_clips = min(num_clips, total_lines)  # Can't have more clips than lines
            
            # Always start with line 1
            animated_indices = [1]
            
            if num_clips > 1:
                # Calculate spacing for remaining clips
                spacing = (total_lines - 1) / (num_clips - 1)
                for i in range(1, num_clips):
                    index = int(round(spacing * i)) + 1  # +1 because lines are 1-indexed
                    animated_indices.append(index)
            
            return animated_indices

        # NEW: Calculate which lines should be animated BEFORE calling Gemini
        use_animated_clips = config.get('use_animated_clips', False)
        num_animated_clips = config.get('num_animated_clips', 0)
        
        animated_line_numbers = []
        if use_animated_clips and num_animated_clips > 0:
            animated_line_numbers = calculate_animated_indices(max_images, num_animated_clips)
        
        animated_instruction = ""
        if animated_line_numbers:
            animated_list = ", ".join(map(str, animated_line_numbers))
            animated_instruction = f"""
IMPORTANT FOR ANIMATED CLIPS:
- Lines {animated_list} should be ANIMATED VIDEO CLIPS (not static images)
- For these lines ONLY: set "is_animated": true and provide a detailed "video_prompt"
- Video prompts should describe: camera movement, subject motion, transitions, cinematic effects
- Example video_prompt: "Camera slowly pans across a futuristic city at sunset, buildings reflect golden light, flying cars move smoothly through the frame, smooth cinematic movement"
- For all OTHER lines: set "is_animated": false and provide normal "image_prompt"
"""
        
        character_instruction = ""
        if config.get('use_character_consistency'):
            character_instruction = """
IMPORTANT FOR CHARACTER CONSISTENCY:
- If this video features a main character/person appearing in multiple scenes
- Mark ONLY the first line where this character clearly appears with "first_character_appearance": true
"""
        
        prompt = f"""
Create a compelling {target_duration} second YouTube Short script about: {topic}

Guidelines:
- Begin with a hook (surprising fact, dramatic question, or bold statement)
- Keep pacing fast and engaging
- Use common, simple, and punchy words
- Each line should be roughly 13-15 words
- Generate EXACTLY {max_images} lines (numbered 1 to {max_images})
- Aim for around {words} words total
- Style: {style}

{animated_instruction}
{character_instruction}

Format as JSON array with EXACTLY {max_images} lines:
[
  {{
    "line_number": 1,
    "text": "Your text here",
    "image_prompt": "Detailed visual description, {style}" OR null if animated,
    "video_prompt": "Detailed motion description with camera movement" OR null if static image,
    "is_animated": true or false
  }},
  ...
]

Remember: Generate exactly {max_images} lines, and lines {', '.join(map(str, animated_line_numbers))} should have video_prompts.
"""
        
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                top_p=0.8,
                max_output_tokens=2048,
            )
        )
        
        response_text = response.text.strip()
        
        json_match = re.search(r'\[[\s\S]*\]', response_text)
        if json_match:
            script_lines = json.loads(json_match.group(0))
        else:
            # Fallback parsing
            lines = [line.strip() for line in response_text.split('\n') if line.strip()]
            script_lines = []
            for i, line in enumerate(lines[:max_images], 1):
                if line and not line.startswith('['):
                    is_animated = i in animated_line_numbers
                    script_lines.append({
                        "line_number": i,
                        "text": line,
                        "image_prompt": None if is_animated else f"{line}, {style}",
                        "video_prompt": f"{line}, smooth camera movement, cinematic" if is_animated else None,
                        "is_animated": is_animated,
                        "first_character_appearance": False
                    })
        
        # Validate and ensure animated lines are correctly marked
        validated = []
        for line in script_lines:
            if isinstance(line, dict) and 'text' in line:
                line_num = line.get('line_number', len(validated) + 1)
                is_animated = line_num in animated_line_numbers
                
                validated.append({
                    "line_number": line_num,
                    "text": line['text'].strip(),
                    "image_prompt": line.get('image_prompt') if not is_animated else None,
                    "video_prompt": line.get('video_prompt') if is_animated else None,
                    "is_animated": is_animated,
                    "first_character_appearance": line.get('first_character_appearance', False)
                })
        
        return validated if validated else get_fallback_script(topic, style)
        
    except Exception as e:
        print(f"Script generation error: {e}")
        return get_fallback_script(topic, style)

def get_fallback_script(topic: str, style: str) -> List[Dict]:
    return [
        {
            "line_number": 1,
            "text": f"Discover the amazing story of {topic}.",
            "image_prompt": f"{topic}, {style}, epic scene",
            "first_character_appearance": False
        },
        {
            "line_number": 2,
            "text": "This incredible tale will change your perspective.",
            "image_prompt": f"{style}, dramatic revelation",
            "first_character_appearance": False
        }
    ]

# ============================================================================
# STEP 2: TTS Audio Generation (unchanged)
# ============================================================================
@app.function(
    image=gpu_image,
    timeout=600,
    secrets=[modal.Secret.from_name("custom-secret")],
)
def generate_tts_audio(job_id: str, script_lines: List[Dict], config: Dict) -> Tuple[Optional[bytes], List[Dict]]:
    """
    Generate TTS audio with Amazon Polly and return sentence-level timestamps
    WITH word-level data embedded for subtitles.
    """
    import boto3
    import os
    import json
    
    try:
        full_text = " ".join([line['text'] for line in script_lines])
        update_job_status(job_id, 2, 40, "Generating speech audio...")

        # Initialize Polly client
        polly = boto3.client(
            'polly',
            region_name='us-east-1',
            aws_access_key_id=os.environ['ACCESS_KEY'],
            aws_secret_access_key=os.environ['SECRETACESS_KEY']
        )

        # --- 1. Generate audio ---
        audio_response = polly.synthesize_speech(
            Text=full_text,
            VoiceId=config.get("tts_voice", "Matthew"),
            Engine="neural",
            OutputFormat="mp3"
        )
        audio_data = audio_response['AudioStream'].read()

        # --- 2. Get word-level speech marks ---
        marks_response = polly.synthesize_speech(
            Text=full_text,
            VoiceId=config.get("tts_voice", "Matthew"),
            OutputFormat="json",
            SpeechMarkTypes=["word"]
        )

        word_timestamps = []
        for line in marks_response["AudioStream"].iter_lines():
            if not line:
                continue
            entry = json.loads(line.decode("utf-8"))
            word_timestamps.append({
                "start": entry["time"] / 1000.0,  # ms -> s
                "value": entry["value"]
            })

        # --- 3. Calculate word end times ---
        for i in range(len(word_timestamps) - 1):
            word_timestamps[i]["end"] = word_timestamps[i+1]["start"]
        if word_timestamps:
            word_timestamps[-1]["end"] = word_timestamps[-1]["start"] + 0.3

        # --- 4. Convert to sentence-level timestamps (for clip timing) ---
        sentence_timestamps = convert_word_to_sentence_timestamps(word_timestamps, script_lines)
        
        # --- 5. CRITICAL: Embed word data + full text for subtitle generation ---
        for sentence in sentence_timestamps:
            sentence['word_timestamps'] = word_timestamps
            sentence['script_lines'] = script_lines
            sentence['full_text'] = full_text  # For punctuation detection

        return audio_data, sentence_timestamps

    except Exception as e:
        print(f"TTS error: {e}")
        return None, []

# ============================================================================
# NEW: Helper Functions for Word-Based Subtitles
# ============================================================================
def group_words_into_chunks(word_timestamps: List[Dict], words_per_chunk: int = 3, 
                            script_lines: List[Dict] = None) -> List[Dict]:
    """
    Group word-level timestamps into 2-3 word chunks for YouTube Shorts style subtitles.
    Preserves original punctuation from script and adds periods at sentence ends.
    Example: "Hello world, how are you" -> ["Hello world,", "how are you."]
    """
    chunks = []
    
    # Build punctuation map from original script lines
    punct_map = {}  # Maps word index -> punctuation
    word_idx = 0
    
    if script_lines:
        import re
        for line in script_lines:
            text = line.get('text', '')
            # Extract words with their punctuation
            words_in_line = re.findall(r'\S+', text)
            
            for word_with_punct in words_in_line:
                # Check if word has punctuation
                if word_with_punct[-1] in '.,!?;':
                    punct_map[word_idx] = word_with_punct[-1]
                word_idx += 1
            
            # Mark end of sentence for period (if not already punctuated)
            if word_idx > 0 and (word_idx - 1) not in punct_map:
                punct_map[word_idx - 1] = '.'
    
    # Group words into chunks
    for i in range(0, len(word_timestamps), words_per_chunk):
        chunk_words = word_timestamps[i:i+words_per_chunk]
        
        if not chunk_words:
            continue
        
        # Build text with original punctuation
        text_parts = []
        for j, w in enumerate(chunk_words):
            word = w['value']
            global_idx = i + j
            
            # Add punctuation if this word has it in original script
            if global_idx in punct_map:
                text_parts.append(word + punct_map[global_idx])
            else:
                text_parts.append(word)
        
        text = " ".join(text_parts)
        start = chunk_words[0]['start']
        end = chunk_words[-1]['end']
        
        chunks.append({
            "text": text,
            "start": start,
            "end": end,
            "duration": end - start
        })
    
    return chunks


def save_video_history(user_id: str, job_id: str, topic: str, config: Dict):
    """Save video metadata to history (limit 5 per user)"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Insert new record
    cursor.execute("""
        INSERT INTO user_video_history (user_id, job_id, topic, created_at, config)
        VALUES (?, ?, ?, ?, ?)
    """, (user_id, job_id, topic, datetime.now().isoformat(), json.dumps(config)))
    
    # Keep only last 5 videos (delete oldest)
    cursor.execute("""
        DELETE FROM user_video_history
        WHERE user_id = ?
        AND id NOT IN (
            SELECT id FROM user_video_history
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 5
        )
    """, (user_id, user_id))
    
    conn.commit()
    conn.close()
    db_volume.commit()

def get_user_video_history(user_id: str) -> List[Dict]:
    """Get user's last 5 videos"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT job_id, topic, created_at, config
        FROM user_video_history
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT 5
    """, (user_id,))
    
    videos = []
    for row in cursor.fetchall():
        videos.append({
            'job_id': row[0],
            'topic': row[1],
            'created_at': row[2],
            'config': json.loads(row[3])
        })
    
    conn.close()
    return videos


def generate_ass_subtitles(subtitle_chunks: List[Dict], output_path: str):
    """
    Generate ASS subtitle file with YouTube Shorts styling:
    - Bold white text with black outline (3px)
    - Shadow (2px) for depth
    - Semi-transparent black background box
    - Centered at bottom (40px margin)
    - Large readable font (52px for 720x1280)
    """
    
    def format_ass_time(seconds: float) -> str:
        """Convert seconds to ASS time format (H:MM:SS.CS)"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        centisecs = int((seconds % 1) * 100)
        return f"{hours}:{minutes:02d}:{secs:02d}.{centisecs:02d}"
    
    # ASS header with professional styling
    ass_content = """[Script Info]
Title: YouTube Shorts Subtitles
ScriptType: v4.00+
WrapStyle: 0
PlayResX: 720
PlayResY: 1280
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,52,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,2,10,10,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    
    # Add each subtitle chunk
    for chunk in subtitle_chunks:
        start = format_ass_time(chunk['start'])
        end = format_ass_time(chunk['end'])
        text = chunk['text']
        
        # Escape special characters for ASS format
        text = text.replace('\n', '\\N')
        
        ass_content += f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n"
    
    # Write file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(ass_content)
    
    print(f"✅ ASS subtitles generated: {len(subtitle_chunks)} chunks")


def generate_srt_from_chunks(subtitle_chunks: List[Dict]) -> str:
    """Generate SRT file from word chunks for download"""
    def format_timestamp(seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    srt_content = ""
    for idx, chunk in enumerate(subtitle_chunks, 1):
        srt_content += f"{idx}\n"
        srt_content += f"{format_timestamp(chunk['start'])} --> {format_timestamp(chunk['end'])}\n"
        srt_content += f"{chunk['text']}\n\n"
    
    return srt_content


def convert_word_to_sentence_timestamps(word_timestamps: List[Dict], script_lines: List[Dict]) -> List[Dict]:
    """
    Convert word-level timestamps to sentence-level timestamps in the same format
    as Unreal Speech.
    Each dict: {"line_number", "text", "start", "end", "duration"}
    """
    sentence_timestamps = []
    word_index = 0

    for line in script_lines:
        words = line['text'].split()
        start = None
        end = None

        for _ in words:
            if word_index < len(word_timestamps):
                word_data = word_timestamps[word_index]
                if start is None:
                    start = word_data['start']
                end = word_data['end']
                word_index += 1

        # fallback if line has no words
        if start is None:
            start = sentence_timestamps[-1]['end'] if sentence_timestamps else 0
        if end is None:
            end = start + len(words) * 0.5  # minimal fallback duration

        sentence_timestamps.append({
            "line_number": line.get('line_number', 0),
            "text": line['text'],
            "start": start,
            "end": end,
            "duration": end - start
        })

    return sentence_timestamps





'''
@app.function(
    image=gpu_image,
    timeout=600,
    secrets=[modal.Secret.from_name("custom-secret")],
)

def generate_tts_audio(job_id: str, script_lines: List[Dict], config: Dict) -> Tuple[Optional[bytes], List[Dict]]:
    """Generate TTS audio with Unreal Speech"""
    import requests
    import time
    
    update_job_status(job_id, 2, 40, 'Generating speech audio...')
    
    try:
        full_text = " ".join([line['text'] for line in script_lines])
        
        headers = {
            "Authorization": f"Bearer {config['unreal_api_key']}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "Text": full_text,
            "VoiceId": config.get('tts_voice', 'Oliver'),
            "Bitrate": "192k",
            "Speed": "0",
            "Pitch": "1",
            "TimestampType": "word"
        }
        
        response = requests.post(
            "https://api.v8.unrealspeech.com/synthesisTasks",
            headers=headers,
            json=payload
        )
        
        if response.status_code != 200:
            raise Exception(f"TTS API error: {response.status_code}")
        
        task_id = response.json()["SynthesisTask"]["TaskId"]
        
        for _ in range(20):
            status_response = requests.get(
                f"https://api.v8.unrealspeech.com/synthesisTasks/{task_id}",
                headers=headers
            )
            
            if status_response.status_code == 200:
                task_status = status_response.json()["SynthesisTask"]["TaskStatus"]
                
                if task_status == "completed":
                    audio_url = status_response.json()["SynthesisTask"]["OutputUri"]
                    timestamps_url = status_response.json()["SynthesisTask"]["TimestampsUri"]
                    
                    audio_data = requests.get(audio_url).content
                    word_timestamps = requests.get(timestamps_url).json()
                    sentence_timestamps = convert_word_to_sentence_timestamps(
                        word_timestamps, script_lines
                    )
                    
                    return audio_data, sentence_timestamps
                    
                elif task_status == "error":
                    raise Exception("TTS task failed")
            
            time.sleep(3)
        
        raise Exception("TTS generation timeout")
        
    except Exception as e:
        print(f"TTS error: {e}")
        return None, []

def convert_word_to_sentence_timestamps(word_timestamps: List[Dict], script_lines: List[Dict]) -> List[Dict]:
    sentence_timestamps = []
    word_index = 0
    
    for line in script_lines:
        words = line['text'].split()
        start = None
        end = None
        
        for _ in words:
            if word_index < len(word_timestamps):
                word_data = word_timestamps[word_index]
                if start is None:
                    start = word_data['start']
                end = word_data['end']
                word_index += 1
        
        if start is None:
            start = sentence_timestamps[-1]['end'] if sentence_timestamps else 0
        if end is None:
            end = start + len(words) * 0.5
        
        sentence_timestamps.append({
            "line_number": line['line_number'],
            "text": line['text'],
            "start": start,
            "end": end,
            "duration": end - start
        })
    
    return sentence_timestamps
'''
# ============================================================================
# STEP 3: Image Generation (UPDATED with InstantID + IP-Adapter)
# ============================================================================

@app.function(
    image=api_image,  # CPU only!
    timeout=1800,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def generate_all_veo_videos(job_id: str, script_lines: List[Dict], config: Dict) -> Dict[int, bytes]:
    """
    CPU function that orchestrates VEO video generation.
    Calls generate_veo_video for each animated line.
    NO GPU CHARGES - runs on cheap CPU!
    """
    update_job_status(job_id, 3, 60, 'Starting VEO video generation...')
    
    veo_data = {}
    animated_lines = [line for line in script_lines if line.get('is_animated', False)]
    
    if not animated_lines:
        print("No animated lines found")
        return veo_data
    
    update_job_status(job_id, 3, 62, f'Generating {len(animated_lines)} animated clips...')
    
    for i, line in enumerate(animated_lines):
        line_num = line['line_number']
        video_prompt = line.get('video_prompt')
        
        if not video_prompt:
            continue
        
        progress = 62 + int((i / len(animated_lines)) * 15)
        update_job_status(job_id, 3, progress, f'Generating animated clip {i+1}/{len(animated_lines)}...')
        
        # Call VEO (CPU function calling CPU function - NO GPU!)
        video_bytes = generate_veo_video.remote(job_id, video_prompt, line_num, config)
        
        if video_bytes:
            veo_data[line_num] = video_bytes
            
            # Save to volume immediately
            video_path = OUTPUT_VOLUME_PATH / f"{job_id}_veo_line_{line_num}.mp4"
            with open(video_path, 'wb') as f:
                f.write(video_bytes)
            output_volume.commit()
            
            print(f"✅ VEO video {i+1}/{len(animated_lines)} saved for line {line_num}")
        else:
            print(f"⚠️ VEO generation failed for line {line_num}")
    
    update_job_status(job_id, 3, 77, f'All {len(veo_data)} animated clips generated!')
    return veo_data


@app.function(
    image=gpu_image,
    gpu="L4",
    retries=2,
    timeout=1800,
    volumes={MODEL_ROOT: volume, OUTPUT_VOLUME_PATH: output_volume}
)
def generate_images(job_id: str, script_lines: List[Dict], config: Dict, 
                    veo_data: Dict[int, bytes]) -> Dict[int, bytes]:
    """
    Generate ONLY static images (no VEO calls!)
    Checks for custom user-uploaded media first
    """
    import torch
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    from PIL import Image
    import io
    import sys
    
    update_job_status(job_id, 3, 78, 'Starting static image generation...')
    
    try:
        image_data = dict(veo_data)
        
        print(f"📥 Received {len(veo_data)} VEO videos from orchestrator")
        
        # LOAD VEO videos from volume
        for line in script_lines:
            if line.get('is_animated', False):
                line_num = line['line_number']
                if line_num not in image_data:
                    video_path = OUTPUT_VOLUME_PATH / f"{job_id}_veo_line_{line_num}.mp4"
                    if video_path.exists():
                        with open(video_path, 'rb') as f:
                            image_data[line_num] = f.read()
                        print(f"✅ Loaded VEO video for line {line_num} from volume")
        
        # CHECK FOR CUSTOM USER MEDIA (NEW!)
        for line in script_lines:
            line_num = line['line_number']
            
            # Check for custom video
            custom_video_path = OUTPUT_VOLUME_PATH / f"{job_id}_custom_video_{line_num}.mp4"
            if custom_video_path.exists():
                with open(custom_video_path, 'rb') as f:
                    image_data[line_num] = f.read()
                print(f"✅ Using custom video for line {line_num}")
                continue
            
            # Check for custom image
            custom_image_path = OUTPUT_VOLUME_PATH / f"{job_id}_custom_image_{line_num}.png"
            if custom_image_path.exists():
                with open(custom_image_path, 'rb') as f:
                    image_data[line_num] = f.read()
                print(f"✅ Using custom image for line {line_num}")
                continue
        
        # Filter to only static lines that don't have custom media
        static_lines = [
            line for line in script_lines 
            if not line.get('is_animated', False) 
            and line['line_number'] not in image_data
        ]
        
        if not static_lines:
            update_job_status(job_id, 3, 90, 'All clips ready (custom media + generated)!')
            return image_data
        
        print(f"🎨 Generating {len(static_lines)} static images...")
        
        # Load SDXL pipeline
        update_job_status(job_id, 3, 80, 'Loading SDXL pipeline for static images...')
        
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
        )
        
        pipe.to("cuda")
        pipe.enable_xformers_memory_efficient_attention()
        pipe.enable_model_cpu_offload()
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.enable_attention_slicing()
        
        # Generation settings
        width, height = 720, 1280
        steps = config.get('image_steps', 35)
        guidance = config.get('guidance_scale', 9.0)
        negative = "blurry, low quality, distorted, disgusting, bloody"
        batch_size = 4
        
        use_style = config.get('use_style_consistency', False)
        use_character = config.get('use_character_consistency', False)
        has_manual_reference = config.get('reference_image_base64') is not None
        
        generator = torch.Generator(device="cuda")
        generator.manual_seed(42)
        
        reference_image = None
        ip_adapter = None
        instantid_pipeline = None
        face_emb = None
        
        
        # ========== INSTANTID SETUP ==========
        if use_character:
            update_job_status(job_id, 3, 66, 'Setting up InstantID for character consistency...')
            
            from InstantID.pipeline_stable_diffusion_xl_instantid import StableDiffusionXLInstantIDPipeline
            from diffusers.models import ControlNetModel
            from insightface.app import FaceAnalysis
            import cv2
            import numpy as np
            
            # Load face detection
            sys.path.insert(0, '/workspace/InstantID')
            app_face = FaceAnalysis(
                name='antelopev2',
                root=str(MODEL_ROOT),
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            app_face.prepare(ctx_id=0, det_size=(640, 640))
            
            # Get reference image
            if has_manual_reference:
                img_data = base64.b64decode(config['reference_image_base64'])
                reference_image = Image.open(io.BytesIO(img_data)).convert('RGB')
                update_job_status(job_id, 3, 67, 'Using uploaded reference for character...')
            else:
                # Find first character appearance (must be non-animated line)
                char_line_index = None
                for idx, line in enumerate(script_lines):
                    if line.get('first_character_appearance', False) and not line.get('is_animated', False):
                        char_line_index = idx
                        break
                
                if char_line_index is not None:
                    update_job_status(job_id, 3, 67, 'Generating character reference...')
                    char_line = script_lines[char_line_index]
                    char_prompt = char_line.get('image_prompt', '')
                    
                    reference_image = pipe(
                        prompt=[char_prompt],
                        negative_prompt=[negative],
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=generator
                    ).images[0]
                    
                    # Store character image
                    img_bytes = io.BytesIO()
                    reference_image.save(img_bytes, format='PNG')
                    image_data[char_line['line_number']] = img_bytes.getvalue()
            
            # Extract face embedding
            if reference_image:
                try:
                    face_image_np = cv2.cvtColor(np.array(reference_image), cv2.COLOR_RGB2BGR)
                    faces = app_face.get(face_image_np)
                    
                    if len(faces) > 0:
                        face_info = faces[0]
                        face_emb = torch.from_numpy(face_info.embedding).unsqueeze(0).to("cuda", torch.float16)
                        
                        # Load ControlNet and switch to InstantID pipeline
                        controlnet = ControlNetModel.from_pretrained(
                            "InstantX/InstantID",
                            subfolder="ControlNetModel",
                            torch_dtype=torch.float16
                        )
                        
                        instantid_pipeline = StableDiffusionXLInstantIDPipeline.from_pretrained(
                            "stabilityai/stable-diffusion-xl-base-1.0",
                            controlnet=controlnet,
                            torch_dtype=torch.float16
                        )
                        instantid_pipeline.to("cuda")
                        
                        # Load IP adapter for InstantID
                        from huggingface_hub import hf_hub_download
                        ip_adapter_path = hf_hub_download(
                            repo_id="InstantX/InstantID",
                            filename="ip-adapter.bin"
                        )
                        instantid_pipeline.load_ip_adapter_instantid(ip_adapter_path)
                        
                        update_job_status(job_id, 3, 68, 'InstantID ready - character face extracted!')
                    else:
                        print("No face detected - falling back to standard generation")
                        use_character = False
                except Exception as e:
                    print(f"InstantID setup failed: {e} - falling back to standard")
                    use_character = False
        
        # ========== IP-ADAPTER SETUP (Style Only) ==========
        elif use_style:
            update_job_status(job_id, 3, 66, 'Setting up IP-Adapter for style consistency...')
            
            sys.path.insert(0, '/workspace/IP-Adapter')
            from ip_adapter import IPAdapterXL
            
            # Get reference image (must be non-animated line)
            if has_manual_reference:
                img_data = base64.b64decode(config['reference_image_base64'])
                reference_image = Image.open(io.BytesIO(img_data)).convert('RGB')
                update_job_status(job_id, 3, 67, 'Using uploaded reference for style...')
            else:
                # Generate first non-animated image as style reference
                first_static_line = None
                for line in script_lines:
                    if not line.get('is_animated', False):
                        first_static_line = line
                        break
                
                if first_static_line:
                    update_job_status(job_id, 3, 67, 'Generating style reference...')
                    first_prompt = first_static_line.get('image_prompt', '')
                    
                    reference_image = pipe(
                        prompt=[first_prompt],
                        negative_prompt=[negative],
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=generator
                    ).images[0]
                    
                    # Store first image
                    img_bytes = io.BytesIO()
                    reference_image.save(img_bytes, format='PNG')
                    image_data[first_static_line['line_number']] = img_bytes.getvalue()
            
            # Initialize IP-Adapter
            if reference_image:
                ip_adapter = IPAdapterXL(
                    pipe,
                    "h94/IP-Adapter",
                    "sdxl_models",
                    "cuda"
                )
                update_job_status(job_id, 3, 68, 'IP-Adapter ready for style transfer!')
        
        # ========== GENERATE STATIC IMAGES (skip animated lines) ==========
        update_job_status(job_id, 3, 70, 'Generating static images...')
        
        # Filter out animated lines - only generate images for non-animated
        static_lines = [line for line in script_lines if not line.get('is_animated', False)]
        
        if not static_lines:
            # All lines are animated, no static images needed
            update_job_status(job_id, 3, 85, 'All clips generated!')
            return image_data
        
        for i in range(0, len(static_lines), batch_size):
            batch_lines = static_lines[i:i+batch_size]
            
            # Skip already generated (from character reference or style reference)
            batch_to_generate = []
            for line in batch_lines:
                if line['line_number'] not in image_data:
                    batch_to_generate.append(line)
            
            if not batch_to_generate:
                continue
            
            batch_prompts = [line.get('image_prompt', '') for line in batch_to_generate]
            
            batch_num = (i // batch_size) + 1
            total_batches = (len(static_lines) + batch_size - 1) // batch_size
            
            update_job_status(
                job_id, 3, 70 + int((i / len(static_lines)) * 15),
                f'Generating image batch {batch_num}/{total_batches}...'
            )
            
            # Generate with appropriate method
            if use_character and instantid_pipeline and face_emb is not None:
                # InstantID generation (tight face matching)
                control_image = reference_image.resize((width, height))
                
                for idx, prompt in enumerate(batch_prompts):
                    images = instantid_pipeline(
                        prompt=prompt,
                        image_embeds=face_emb,
                        image=control_image,
                        controlnet_conditioning_scale=config.get('character_pose_strength', 0.8),
                        ip_adapter_scale=config.get('character_strength', 0.85),
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                    ).images
                    
                    line_number = batch_to_generate[idx]['line_number']
                    img_bytes = io.BytesIO()
                    images[0].save(img_bytes, format='PNG')
                    image_data[line_number] = img_bytes.getvalue()
            
            elif use_style and ip_adapter and reference_image:
                # IP-Adapter style transfer (loose style matching)
                images = ip_adapter.generate(
                    pil_image=reference_image,
                    prompt=batch_prompts,
                    negative_prompt=[negative] * len(batch_prompts),
                    num_samples=len(batch_prompts),
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    width=width,
                    height=height,
                    scale=config.get('style_strength', 0.4),
                    seed=42
                )
                
                for idx, img in enumerate(images):
                    line_number = batch_to_generate[idx]['line_number']
                    img_bytes = io.BytesIO()
                    img.save(img_bytes, format='PNG')
                    image_data[line_number] = img_bytes.getvalue()
            
            else:
                # Standard SDXL generation
                images = pipe(
                    prompt=batch_prompts,
                    negative_prompt=[negative] * len(batch_prompts),
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    width=width,
                    height=height,
                    generator=generator
                ).images
                
                for idx, img in enumerate(images):
                    line_number = batch_to_generate[idx]['line_number']
                    img_bytes = io.BytesIO()
                    img.save(img_bytes, format='PNG')
                    image_data[line_number] = img_bytes.getvalue()
        
        update_job_status(job_id, 3, 85, 'All images and videos generated!')
        return image_data
        
    except Exception as e:
        print(f"Image generation error: {e}")
        raise


@app.function(
    image=gpu_image,
    timeout=300,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def generate_subtitles(job_id: str, timestamps: List[Dict]) -> str:
    """Generate SRT subtitle file from timestamps"""
    
    def format_timestamp(seconds: float) -> str:
        """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    srt_content = ""
    
    for idx, segment in enumerate(timestamps, 1):
        start = segment['start']
        end = segment['end']
        text = segment['text']
        
        srt_content += f"{idx}\n"
        srt_content += f"{format_timestamp(start)} --> {format_timestamp(end)}\n"
        srt_content += f"{text}\n\n"
    
    # Save to volume
    subtitle_path = OUTPUT_VOLUME_PATH / f"{job_id}_subtitles.srt"
    with open(subtitle_path, 'w', encoding='utf-8') as f:
        f.write(srt_content)
    
    output_volume.commit()
    
    print(f"✅ Subtitles generated: {len(timestamps)} segments")
    return srt_content



# ============================================================================
# STEP 4: Video Assembly (unchanged)
# ============================================================================
# ============================================================================
# STEP 4: Video Assembly (UPDATED - with inline subtitles)
# ============================================================================
@app.function(
    image=gpu_image,
    timeout=900,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def create_video(job_id: str, script_lines: List[Dict], audio_data: bytes, 
                 timestamps: List[Dict], image_data: Dict[int, bytes], 
                 config: Dict) -> Optional[bytes]:
    import os
    import subprocess

    update_job_status(job_id, 4, 85, 'Assembling video with FFmpeg...')

    try:
        # Write audio to file
        audio_path = f"/tmp/{job_id}_audio.mp3"
        with open(audio_path, 'wb') as f:
            f.write(audio_data)
        
        # Get audio duration
        probe_cmd = [
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', audio_path
        ]
        audio_duration = float(subprocess.check_output(probe_cmd).decode().strip())

        durations = {t["line_number"]: t.get("duration", 4.0) for t in timestamps}
        
        # Save all media to disk
        clip_paths = []
        for i, line in enumerate(script_lines):
            line_num = line["line_number"]
            duration = durations.get(line_num, 4.0)
            media_bytes = image_data.get(line_num)

            if not media_bytes:
                print(f"⚠️ No media data for line {line_num}, skipping...")
                continue

            is_animated = line.get('is_animated', False)

            if is_animated:
                # Save video clip
                video_path = f"/tmp/{job_id}_clip_{i:03d}.mp4"
                with open(video_path, 'wb') as f:
                    f.write(media_bytes)
                
                # Trim/extend video to match duration using FFmpeg
                trimmed_path = f"/tmp/{job_id}_trimmed_{i:03d}.mp4"
                trim_cmd = [
                    'ffmpeg', '-i', video_path, '-t', str(duration),
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                    '-an',  # No audio in clips
                    '-y', trimmed_path
                ]
                subprocess.run(trim_cmd, check=True, capture_output=True)
                clip_paths.append((trimmed_path, duration, 'video', i))
                
            else:
                # Save image
                image_path = f"/tmp/{job_id}_img_{i:03d}.png"
                with open(image_path, 'wb') as f:
                    f.write(media_bytes)
                
                # Convert image to video with zoom effect using FFmpeg
                video_path = f"/tmp/{job_id}_clip_{i:03d}.mp4"
                
                # Zoom filter: scale from 1.0 to 1.05 over duration (2% zoom)
                # Smooth zoom-in using zoompan (slightly slower but better motion)
                zoom_filter = f"zoompan=z='min(zoom+0.0005,1.05)':d={int(duration*25)}:s=720x1280"

                
                ffmpeg_cmd = [
                    'ffmpeg',
                    '-loop', '1', '-i', image_path,
                    '-t', str(duration),
                    '-vf', zoom_filter,
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                    '-pix_fmt', 'yuv420p',
                    '-y', video_path
                ]
                subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
                clip_paths.append((video_path, duration, 'image', i))
            
            print(f"✅ Processed clip {i+1}/{len(script_lines)}")

        if not clip_paths:
            raise Exception("No valid clips to create video")

        # Add fade-in to first clip, fade-out to last clip
        for idx, (path, duration, media_type, i) in enumerate(clip_paths):
            fade_path = f"/tmp/{job_id}_fade_{i:03d}.mp4"
            
            if idx == 0 and idx == len(clip_paths) - 1:
                # Single clip: both fades
                fade_filter = f"fade=t=in:st=0:d=0.5,fade=t=out:st={duration-0.5}:d=0.5"
            elif idx == 0:
                # First clip: fade in
                fade_filter = "fade=t=in:st=0:d=0.5"
            elif idx == len(clip_paths) - 1:
                # Last clip: fade out
                fade_filter = f"fade=t=out:st={duration-0.5}:d=0.5"
            else:
                # No fade
                fade_filter = None
            
            if fade_filter:
                fade_cmd = [
                    'ffmpeg', '-i', path, '-vf', fade_filter,
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                    '-an', '-y', fade_path
                ]
                subprocess.run(fade_cmd, check=True, capture_output=True)
                clip_paths[idx] = (fade_path, duration, media_type, i)

        # Extend last clip if needed to match audio duration
        total_duration = sum(d for _, d, _, _ in clip_paths)
        if total_duration < audio_duration:
            last_path, last_dur, media_type, i = clip_paths[-1]
            new_duration = last_dur + (audio_duration - total_duration)
            extended_path = f"/tmp/{job_id}_extended_{i:03d}.mp4"
            
            extend_cmd = [
                'ffmpeg', '-i', last_path,
                '-vf', f"tpad=stop_mode=clone:stop_duration={audio_duration - total_duration}",
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                '-an', '-y', extended_path
            ]
            subprocess.run(extend_cmd, check=True, capture_output=True)
            clip_paths[-1] = (extended_path, new_duration, media_type, i)

        # Create concat file for FFmpeg
        concat_file = f"/tmp/{job_id}_concat.txt"
        with open(concat_file, 'w') as f:
            for path, _, _, _ in clip_paths:
                f.write(f"file '{path}'\n")

        # Concatenate all clips
        concat_video = f"/tmp/{job_id}_concat.mp4"
        concat_cmd = [
            'ffmpeg', '-f', 'concat', '-safe', '0', '-i', concat_file,
            '-c', 'copy', '-y', concat_video
        ]
        subprocess.run(concat_cmd, check=True, capture_output=True)

        # Add audio
        video_with_audio = f"/tmp/{job_id}_with_audio.mp4"
        audio_cmd = [
            'ffmpeg', '-i', concat_video, '-i', audio_path,
            '-c:v', 'copy', '-c:a', 'aac', '-shortest',
            '-y', video_with_audio
        ]
        subprocess.run(audio_cmd, check=True, capture_output=True)

        # ======================================================================
        # ADD SUBTITLES WITH FFMPEG
        # ======================================================================
        if config.get('subtitles_enabled', False):
            update_job_status(job_id, 4, 90, 'Adding subtitles with FFmpeg...')
            
            word_timestamps = timestamps[0].get('word_timestamps', [])
            script_lines_data = timestamps[0].get('script_lines', script_lines)
            
            if word_timestamps:
                # Group words into chunks with original punctuation
                subtitle_chunks = group_words_into_chunks(
                    word_timestamps, 
                    words_per_chunk=3, 
                    script_lines=script_lines_data
                )
                
                # Generate ASS subtitle file
                ass_path = f"/tmp/{job_id}_subtitles.ass"
                generate_ass_subtitles(subtitle_chunks, ass_path)
                
                # Apply subtitles
                output_path = f"/tmp/{job_id}_final_video.mp4"
                subtitle_cmd = [
                    'ffmpeg', '-i', video_with_audio,
                    '-vf', f"ass={ass_path}",
                    '-c:a', 'copy',
                    '-y', output_path
                ]
                subprocess.run(subtitle_cmd, check=True, capture_output=True)
                print("✅ FFmpeg subtitles added")
            else:
                output_path = video_with_audio
        else:
            output_path = video_with_audio

        # Read final video
        with open(output_path, 'rb') as f:
            video_bytes = f.read()

        # Save to volume
        volume_video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"
        volume_audio_path = OUTPUT_VOLUME_PATH / f"{job_id}_audio.mp3"
        
        with open(volume_video_path, 'wb') as f:
            f.write(video_bytes)
        with open(volume_audio_path, 'wb') as f:
            f.write(audio_data)
        
        # Generate SRT for download (optional)
        if config.get('subtitles_enabled', False) and word_timestamps:
            subtitle_path = OUTPUT_VOLUME_PATH / f"{job_id}_subtitles.srt"
            script_lines_data = timestamps[0].get('script_lines', script_lines)
            subtitle_chunks = group_words_into_chunks(
                word_timestamps, 
                words_per_chunk=3, 
                script_lines=script_lines_data
            )
            srt_content = generate_srt_from_chunks(subtitle_chunks)
            with open(subtitle_path, 'w', encoding='utf-8') as f:
                f.write(srt_content)

        output_volume.commit()
        print(f"✅ All files saved to volume")
        
        import time
        time.sleep(1)
        output_volume.reload()
        print(f"✅ Video confirmed: {volume_video_path.exists()}")

        # Cleanup
        temp_files = [audio_path, concat_file, concat_video, video_with_audio, output_path]
        if config.get('subtitles_enabled', False):
            temp_files.append(ass_path)
        for path, _, _, i in clip_paths:
            temp_files.append(path)
            temp_files.append(f"/tmp/{job_id}_img_{i:03d}.png")
            temp_files.append(f"/tmp/{job_id}_clip_{i:03d}.mp4")
            temp_files.append(f"/tmp/{job_id}_trimmed_{i:03d}.mp4")
            temp_files.append(f"/tmp/{job_id}_fade_{i:03d}.mp4")
            temp_files.append(f"/tmp/{job_id}_extended_{i:03d}.mp4")
        
        for p in temp_files:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception as e:
                    pass

        return video_bytes

    except Exception as e:
        print(f"Video creation error: {e}")
        import traceback
        traceback.print_exc()
        return None
# ============================================================================
# MAIN ORCHESTRATION
# ============================================================================
@app.function(
    image=api_image,
    timeout=3600,
    volumes={OUTPUT_VOLUME_PATH: output_volume}  # Keep for reading VEO files
)
def process_video_generation(job_id: str, topic: str, config: Dict):
    """Main orchestration - create_video now handles volume saving"""
    try:
        update_job_status(job_id, 0, 5, 'Starting pipeline...')
        
        # Step 1: Generate script
        script_lines = generate_script.remote(job_id, topic, config)
        
        job_data = dict(job_storage[job_id])
        job_data['script_data'] = script_lines
        job_storage[job_id] = job_data

        if config.get('interactive_edit', False):
            update_job_status(job_id, 1, 25, 'Script ready for editing. Waiting for user...')
            job_data['status'] = 'waiting_for_edit'
            job_storage[job_id] = job_data
            return
        
        # Step 2: Generate TTS
        audio_data, timestamps = generate_tts_audio.remote(job_id, script_lines, config)
        if not audio_data:
            raise Exception("TTS generation failed")
        
        # Step 3a: Generate VEO videos (CPU)
        veo_data = generate_all_veo_videos.remote(job_id, script_lines, config)
        
        # Step 3b: Generate static images (GPU)
        image_data = generate_images.remote(job_id, script_lines, config, veo_data)
        
        # Step 4: Create video (now saves to volume internally!)
        video_bytes = create_video.remote(job_id, script_lines, audio_data, timestamps, image_data, config)
        if not video_bytes:
            raise Exception("Video creation failed")
        
        video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"
        audio_path = OUTPUT_VOLUME_PATH / f"{job_id}_audio.mp3"
        
        print(f"💾 Double-saving video to volume in orchestrator...")
        with open(video_path, 'wb') as f:
            f.write(video_bytes)
        
        with open(audio_path, 'wb') as f:
            f.write(audio_data)
        
        output_volume.commit()
        print(f"✅ Video double-saved and committed: {video_path.exists()}")

        # No need to save again - create_video already did it!
        print(f"✅ Video saved to volume by create_video function")
        
        # Update job status
        job_data = dict(job_storage[job_id])
        job_data.update({
            'status': 'completed',
            'step': 5,
            'progress': 100,
            'message': 'Video generation complete!',
            'video_ready': True,
            'audio_ready': True,
        })
        job_storage[job_id] = job_data
        
        print(f"✅ Job {job_id} completed successfully")
        
    except Exception as e:
        print(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        
        job_data = dict(job_storage.get(job_id, {}))
        job_data.update({
            'status': 'error',
            'error': str(e),
            'message': f'Generation failed: {str(e)}'
        })
        job_storage[job_id] = job_data


@app.function(
    image=api_image,
    timeout=3600,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def continue_video_generation(job_id: str, script_lines: List[Dict], config: Dict):
    """Continue generation after user edits script"""
    try:
        audio_data, timestamps = generate_tts_audio.remote(job_id, script_lines, config)
        if not audio_data:
            raise Exception("TTS generation failed")
        
        # VEO on CPU first
        veo_data = generate_all_veo_videos.remote(job_id, script_lines, config)
        
        # Then static images on GPU
        image_data = generate_images.remote(job_id, script_lines, config, veo_data)
        
        # Create video (saves to volume internally)
        video_bytes = create_video.remote(job_id, script_lines, audio_data, timestamps, image_data, config)
        if not video_bytes:
            raise Exception("Video creation failed")
        
        print(f"✅ Video saved to volume by create_video function")
        
        job_data = dict(job_storage[job_id])
        job_data.update({
            'status': 'completed',
            'step': 5,
            'progress': 100,
            'message': 'Video generation complete!',
            'video_ready': True,
            'audio_ready': True,
        })
        job_storage[job_id] = job_data
        
    except Exception as e:
        print(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        
        job_data = dict(job_storage.get(job_id, {}))
        job_data.update({
            'status': 'error',
            'error': str(e),
            'message': f'Generation failed: {str(e)}'
        })
        job_storage[job_id] = job_data

    

@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_volume_storage():
    """Test that volume storage works without generating a video"""
    import uuid
    
    test_job_id = str(uuid.uuid4())
    
    # Create dummy video data (1MB)
    dummy_video = b"dummy video content" * 50000  # ~1MB
    dummy_audio = b"dummy audio content" * 10000  # ~200KB
    
    # Save to volume
    video_path = OUTPUT_VOLUME_PATH / f"{test_job_id}_video.mp4"
    audio_path = OUTPUT_VOLUME_PATH / f"{test_job_id}_audio.mp3"
    
    with open(video_path, 'wb') as f:
        f.write(dummy_video)
    with open(audio_path, 'wb') as f:
        f.write(dummy_audio)
    
    output_volume.commit()
    
    # Try to read back
    with open(video_path, 'rb') as f:
        read_video = f.read()
    
    # Verify
    assert read_video == dummy_video, "Video data mismatch!"
    
    print(f"✅ Test passed! Job ID: {test_job_id}")
    print(f"   Video size: {len(dummy_video)} bytes")
    print(f"   Audio size: {len(dummy_audio)} bytes")
    
    return test_job_id

@app.local_entrypoint()
def main(
    topic: str,
    style: str = "Epic, hyperrealistic illustration",
    tts_voice: str = "Matthew",
    image_steps: int = 35,
    guidance_scale: float = 9.0,
    target_duration: int = 60,
    use_style_consistency: bool = False,
    use_character_consistency: bool = False,
    style_strength: float = 0.4,
    character_strength: float = 0.85,
    character_pose_strength: float = 0.8,
    use_animated_clips: bool = False,
    num_animated_clips: int = 0,
    reference_image_path: str = None,
):
    """Run video generation from terminal with VEO animation support"""
    import uuid
    from datetime import datetime
    
    # Build config from CLI args
    config = {
        'style': style,
        'tts_voice': tts_voice,
        'image_steps': image_steps,
        'guidance_scale': guidance_scale,
        'target_duration': target_duration,
        'interactive_edit': False,
        'subtitles_enabled': True,
        'use_style_consistency': use_style_consistency,
        'use_character_consistency': use_character_consistency,
        'style_strength': style_strength,
        'character_strength': character_strength,
        'character_pose_strength': character_pose_strength,
        'use_animated_clips': use_animated_clips,
        'num_animated_clips': num_animated_clips,
        'reference_image_base64': None,
    }
    
    # Handle reference image if provided
    if reference_image_path:
        with open(reference_image_path, 'rb') as f:
            img_data = f.read()
            config['reference_image_base64'] = base64.b64encode(img_data).decode()
    
    job_id = str(uuid.uuid4())
    
    # CRITICAL: Initialize job in storage BEFORE calling pipeline
    job_data = {
        'status': 'queued',
        'step': 0,
        'progress': 0,
        'message': 'Job queued for processing...',
        'error': None,
        'created_at': datetime.now().isoformat(),
        'files': {},
        'config': config
    }
    job_storage[job_id] = job_data
    
    print(f"🎬 Starting generation with job_id: {job_id}")
    
    # Run the pipeline
    process_video_generation.remote(job_id, topic, config)
    
    print(f"✅ Complete! Output saved to volume: {job_id}_video.mp4")
    return job_id

@app.function(
    image=api_image,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def list_videos():
    """See all videos in the volume"""
    for file in OUTPUT_VOLUME_PATH.iterdir():
        if file.suffix == '.mp4':
            size_mb = file.stat().st_size / (1024*1024)
            print(f"📹 {file.name} ({size_mb:.2f} MB)")

@app.local_entrypoint()
def list():
    list_videos.remote()


@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def download_video_from_volume(job_id: str) -> bytes:
    """Download video from Modal volume and return bytes"""
    video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"
    
    if not video_path.exists():
        print(f"❌ Video not found in volume: {video_path}")
        return None
    
    # Read from volume
    with open(video_path, 'rb') as f:
        video_bytes = f.read()
    
    print(f"✅ Video read from volume: {len(video_bytes)/(1024*1024):.2f} MB")
    return video_bytes


@app.local_entrypoint()
def download(job_id: str, output_file: str = "video.mp4"):
    """Download a video to local machine"""
    video_bytes = download_video_from_volume.remote(job_id)
    
    if video_bytes:
        with open(output_file, 'wb') as f:
            f.write(video_bytes)
        print(f"✅ Saved to: {output_file}")
        print(f"   Open with: open {output_file}")


# ============================================================================
# VOLUME TESTING FUNCTIONS - Test without full pipeline
# ============================================================================

# Test 1: Simple write/read test
@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_volume_write_read():
    """Test basic volume write and read"""
    import uuid
    
    test_job_id = str(uuid.uuid4())
    
    print(f"🧪 Testing volume with job_id: {test_job_id}")
    
    # Create test data
    test_video = b"TEST VIDEO CONTENT " * 1000  # ~20KB
    test_audio = b"TEST AUDIO CONTENT " * 500   # ~10KB
    
    # Write to volume
    video_path = OUTPUT_VOLUME_PATH / f"{test_job_id}_video.mp4"
    audio_path = OUTPUT_VOLUME_PATH / f"{test_job_id}_audio.mp3"
    
    print(f"📝 Writing to: {video_path}")
    with open(video_path, 'wb') as f:
        f.write(test_video)
    
    with open(audio_path, 'wb') as f:
        f.write(test_audio)
    
    # CRITICAL: Commit changes
    output_volume.commit()
    print("✅ Volume committed")
    
    # Try to read back immediately
    with open(video_path, 'rb') as f:
        read_video = f.read()
    
    with open(audio_path, 'rb') as f:
        read_audio = f.read()
    
    # Verify
    assert read_video == test_video, "❌ Video data mismatch!"
    assert read_audio == test_audio, "❌ Audio data mismatch!"
    
    print(f"✅ Write/Read test PASSED!")
    print(f"   Video: {len(test_video)} bytes")
    print(f"   Audio: {len(test_audio)} bytes")
    
    return {
        'success': True,
        'job_id': test_job_id,
        'video_size': len(test_video),
        'audio_size': len(test_audio),
        'video_path': str(video_path),
        'audio_path': str(audio_path)
    }


# Test 2: List all files in volume
@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_list_volume_contents():
    """List all files currently in the volume"""
    print(f"📁 Listing contents of: {OUTPUT_VOLUME_PATH}")
    
    files = []
    for file in OUTPUT_VOLUME_PATH.iterdir():
        size_mb = file.stat().st_size / (1024*1024)
        file_info = {
            'name': file.name,
            'size_mb': round(size_mb, 2),
            'is_file': file.is_file(),
            'suffix': file.suffix
        }
        files.append(file_info)
        print(f"  📄 {file.name} ({size_mb:.2f} MB)")
    
    print(f"\n✅ Total files: {len(files)}")
    return {'total_files': len(files), 'files': files}


# Test 3: Test specific job_id retrieval (simulate API download)
@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_retrieve_by_job_id(job_id: str):
    """Test retrieving files by job_id (simulates API download)"""
    print(f"🔍 Looking for job_id: {job_id}")
    
    video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"
    audio_path = OUTPUT_VOLUME_PATH / f"{job_id}_audio.mp3"
    
    result = {
        'job_id': job_id,
        'video_exists': video_path.exists(),
        'audio_exists': audio_path.exists(),
    }
    
    if video_path.exists():
        result['video_size_mb'] = round(video_path.stat().st_size / (1024*1024), 2)
        print(f"✅ Video found: {result['video_size_mb']} MB")
    else:
        print(f"❌ Video NOT found at: {video_path}")
    
    if audio_path.exists():
        result['audio_size_mb'] = round(audio_path.stat().st_size / (1024*1024), 2)
        print(f"✅ Audio found: {result['audio_size_mb']} MB")
    else:
        print(f"❌ Audio NOT found at: {audio_path}")
    
    # List what IS in the volume
    print(f"\n📁 Volume contents:")
    for file in OUTPUT_VOLUME_PATH.iterdir():
        print(f"  - {file.name}")
    
    return result


# Test 4: Test write from one function, read from another (cross-function test)
@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_write_file(job_id: str):
    """Write a test file to volume"""
    content = f"Test content for {job_id} - {datetime.now().isoformat()}".encode()
    
    video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"
    with open(video_path, 'wb') as f:
        f.write(content)
    
    output_volume.commit()
    
    print(f"✅ Written {len(content)} bytes to {video_path}")
    return {'success': True, 'path': str(video_path), 'size': len(content)}


@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_read_file(job_id: str):
    """Read a test file from volume (separate function)"""
    video_path = OUTPUT_VOLUME_PATH / f"{job_id}_video.mp4"
    
    if not video_path.exists():
        return {'success': False, 'error': 'File not found', 'path': str(video_path)}
    
    with open(video_path, 'rb') as f:
        content = f.read()
    
    print(f"✅ Read {len(content)} bytes from {video_path}")
    return {'success': True, 'content': content.decode(), 'size': len(content)}


# Test 5: Cleanup test files
@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def test_cleanup_test_files():
    """Remove test files from volume"""
    import re
    
    removed = []
    
    for file in OUTPUT_VOLUME_PATH.iterdir():
        # Remove files that look like test UUIDs or start with "test_"
        if len(file.stem) == 36 or file.name.startswith('test_'):
            try:
                file.unlink()
                removed.append(file.name)
                print(f"🗑️  Removed: {file.name}")
            except Exception as e:
                print(f"❌ Failed to remove {file.name}: {e}")
    
    if removed:
        output_volume.commit()
        print(f"\n✅ Cleaned up {len(removed)} test files")
    else:
        print("ℹ️  No test files to clean up")
    
    return {'removed_count': len(removed), 'removed_files': removed}


# ============================================================================
# CLI ENTRYPOINTS FOR TESTING
# ============================================================================

@app.local_entrypoint()
def test_volume():
    """Run basic volume write/read test"""
    print("=" * 60)
    print("TESTING VOLUME STORAGE")
    print("=" * 60)
    result = test_volume_write_read.remote()
    print(f"\n📊 Result: {result}")
    return result


@app.local_entrypoint()
def list_volume():
    """List all files in volume"""
    print("=" * 60)
    print("VOLUME CONTENTS")
    print("=" * 60)
    result = test_list_volume_contents.remote()
    return result


@app.local_entrypoint()
def check_job(job_id: str):
    """Check if specific job files exist in volume"""
    print("=" * 60)
    print(f"CHECKING JOB: {job_id}")
    print("=" * 60)
    result = test_retrieve_by_job_id.remote(job_id)
    print(f"\n📊 Result: {result}")
    return result


@app.local_entrypoint()
def test_cross_function(job_id: str = None):
    """Test writing in one function and reading in another"""
    import uuid
    
    test_id = job_id or str(uuid.uuid4())
    
    print("=" * 60)
    print(f"CROSS-FUNCTION TEST: {test_id}")
    print("=" * 60)
    
    # Write
    print("\n1️⃣  Writing file...")
    write_result = test_write_file.remote(test_id)
    print(f"   Result: {write_result}")
    
    # Read
    print("\n2️⃣  Reading file...")
    read_result = test_read_file.remote(test_id)
    print(f"   Result: {read_result}")
    
    if read_result.get('success'):
        print("\n✅ CROSS-FUNCTION TEST PASSED!")
    else:
        print("\n❌ CROSS-FUNCTION TEST FAILED!")
    
    return {'write': write_result, 'read': read_result}


@app.local_entrypoint()
def cleanup_tests():
    """Remove all test files from volume"""
    print("=" * 60)
    print("CLEANING UP TEST FILES")
    print("=" * 60)
    result = test_cleanup_test_files.remote()
    return result


# ============================================================================
# API ENDPOINT FOR WEB TESTING
# ============================================================================

# Add these to your existing Flask app in the api() function:
"""
@web_app.route('/api/test/volume', methods=['GET'])
def api_test_volume():
    '''Test volume from web UI'''
    result = test_volume_write_read.remote()
    return jsonify(result)

@web_app.route('/api/test/list', methods=['GET'])
def api_list_volume():
    '''List volume contents from web UI'''
    result = test_list_volume_contents.remote()
    return jsonify(result)

@web_app.route('/api/test/check/<job_id>', methods=['GET'])
def api_check_job(job_id):
    '''Check if job files exist'''
    result = test_retrieve_by_job_id.remote(job_id)
    return jsonify(result)
"""

# Test with one of your REAL job IDs from the volume list
@app.local_entrypoint()
def debug_real_job():
    """Check a real job that we know exists in the volume"""
    
    # This job definitely exists in your volume
    real_job_id = "1306655d-4986-42ec-aec7-79635dce7d50"
    
    print("=" * 60)
    print(f"DEBUGGING REAL JOB: {real_job_id}")
    print("=" * 60)
    
    # Check volume
    result = test_retrieve_by_job_id.remote(real_job_id)
    print(f"\n📊 Volume check: {result}")
    
    # Check job storage Dict
    print(f"\n🔍 Checking job_storage Dict...")
    if real_job_id in job_storage:
        job_data = job_storage[real_job_id]
        print(f"✅ Job found in Dict!")
        print(f"   Status: {job_data.get('status')}")
        print(f"   Video ready: {job_data.get('video_ready')}")
        print(f"   Audio ready: {job_data.get('audio_ready')}")
    else:
        print(f"❌ Job NOT found in job_storage Dict!")
        print(f"   This is likely your problem!")
        print(f"\n💡 The job completed but was never added to job_storage,")
        print(f"   or job_storage Dict was cleared/reset.")
    
    return result


# Also add a function to check ALL jobs in volume vs job_storage
@app.function(
    image=api_image,
    timeout=60,
    volumes={OUTPUT_VOLUME_PATH: output_volume}
)
def compare_volume_to_storage():
    """Compare what's in volume vs what's in job_storage"""
    
    # Get all job IDs from volume
    volume_jobs = set()
    for file in OUTPUT_VOLUME_PATH.iterdir():
        if file.suffix in ['.mp4', '.mp3']:
            job_id = file.stem.rsplit('_', 1)[0]  # Remove _video or _audio
            volume_jobs.add(job_id)
    
    # Get all job IDs from storage
    storage_jobs = set(job_storage.keys())
    
    # Compare
    in_volume_not_storage = volume_jobs - storage_jobs
    in_storage_not_volume = storage_jobs - volume_jobs
    in_both = volume_jobs & storage_jobs
    
    print(f"📊 COMPARISON RESULTS:")
    print(f"   In volume: {len(volume_jobs)} jobs")
    print(f"   In storage Dict: {len(storage_jobs)} jobs")
    print(f"   In both: {len(in_both)} jobs")
    print(f"   In volume but NOT in storage: {len(in_volume_not_storage)} jobs")
    print(f"   In storage but NOT in volume: {len(in_storage_not_volume)} jobs")
    
    if in_volume_not_storage:
        print(f"\n⚠️  ORPHANED VIDEOS (in volume but not in job_storage):")
        for job_id in list(in_volume_not_storage)[:5]:  # Show first 5
            print(f"      - {job_id}")
    
    return {
        'volume_jobs': len(volume_jobs),
        'storage_jobs': len(storage_jobs),
        'in_both': len(in_both),
        'orphaned': list(in_volume_not_storage)
    }


@app.local_entrypoint()
def compare():
    """Compare volume contents with job_storage"""
    print("=" * 60)
    print("COMPARING VOLUME vs JOB_STORAGE")
    print("=" * 60)
    result = compare_volume_to_storage.remote()
    print(f"\n📊 Result: {result}")
    return result



