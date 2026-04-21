# 🎨 Sketchey.com - Professional Image Processing Suite

A powerful web-based image processing application built with Flask and OpenCV. Transform your photos with artistic filters, professional editing tools, and real-time previews.

## ✨ Features

### 🖼️ Image Management
- **Drag & Drop Upload** - Easy file upload interface
- **Multiple Formats** - PNG, JPG, GIF, BMP, WebP (up to 10MB)
- **Session Management** - Auto-save and restore functionality

### 🎭 Image Filters
**Basic Filters:**
- Grayscale
- Gaussian Blur
- Sharpen
- Rotate (90°, 180°, 270°)
- Flip (Horizontal/Vertical)

**Artistic Filters:**
- ✏️ **Pencil Sketch** - Convert photos to hand-drawn sketches
- 🎪 **Cartoon Effect** - Turn images into cartoon-style art

### 🔧 Professional Editing
- Brightness/Contrast Adjustment
- Saturation Control
- Gamma Correction
- Advanced Color Processing

### 💾 Export
- One-click download of processed images
- Preserved original quality

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Local Installation

1. **Clone the repository:**
```bash
git clone https://github.com/your-username/sketchey.com.git
cd sketchey.com
```

2. **Create virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the application:**
```bash
python app.py
```

5. **Open your browser** and navigate to: `http://127.0.0.1:5000`

## 🌐 Deployment

### Hostinger Deployment (Current Setup)

This repository is configured for Hostinger with Passenger WSGI support.

**Step-by-step Hostinger deployment:**

1. **Upload files** to `public_html/`:
   - `app.py`
   - `passenger_wsgi.py`
   - `requirements.txt`
   - `templates/` folder
   - `static/` folder

2. **Configure Python app** in hPanel:
   - Go to **Advanced → Python**
   - Application root: `public_html`
   - Startup file: `passenger_wsgi.py`
   - Python version: 3.10+

3. **Install dependencies** via SSH/Terminal:
```bash
cd ~/public_html
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

4. **Create `.htaccess`** file in `public_html/`:
```apache
PassengerEnabled On
PassengerPython /home/YOUR_USERNAME/public_html/venv/bin/python
```
*(Replace YOUR_USERNAME with your Hostinger username)*

5. **Restart the application** from hPanel Python section

### Alternative Platforms

**Railway (Recommended for Flask)**
```bash
npm install -g @railway/cli
railway login
railway init
railway up
```

**Render**
```bash
# Connect GitHub repo to Render
# Build Command: pip install -r requirements.txt
# Start Command: python app.py
```

**Fly.io**
```bash
fly launch
fly deploy
```

> **Note:** Netlify and Vercel are not suitable for Flask applications as they only support static sites.

## 📁 Project Structure

```
sketchey.com/
├── app.py                 # Main Flask application
├── passenger_wsgi.py      # Hostinger Passenger entrypoint
├── requirements.txt       # Python dependencies
├── .htaccess             # Passenger configuration (create manually)
├── templates/
│   └── index.html        # Main UI template
├── static/               # Generated & static assets
└── README.md            # Documentation
```

## 🔧 Requirements.txt

```
Flask==2.3.3
opencv-python-headless==4.8.1.78
numpy==1.24.3
Pillow==10.0.1
Werkzeug==2.3.7
```

## 🛠️ Development

### Enable Debug Mode
```bash
export FLASK_DEBUG=true
python app.py
```

### Production with Gunicorn
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main application page |
| `/upload` | POST | Upload image file |
| `/apply_filter` | POST | Apply selected filter |
| `/restore` | POST | Revert to original image |
| `/download/<filename>` | GET | Download processed image |
| `/check_session` | GET | Verify session status |
| `/clear_session` | POST | Clear current session data |

## 🛡️ Troubleshooting

### Hostinger Common Issues

**Error: "Passenger cannot find Python"**
- Verify `.htaccess` has correct username
- Check venv path: `ls ~/public_html/venv/bin/python`

**OpenCV import error**
```bash
pip uninstall opencv-python
pip install opencv-python-headless
```

**View logs:**
```bash
cat ~/logs/error.log
```

### Local Development Issues

**Port already in use:**
```bash
kill $(lsof -t -i:5000)
python app.py
```

## 🎯 Future Roadmap

- [ ] User authentication
- [ ] Batch processing
- [ ] More AI-powered filters
- [ ] Image history timeline
- [ ] Export to social media formats

## 📄 License

This project is developed and maintained by **Ehtasham Arif**.

All rights reserved.

## 🤝 Support

For issues or questions:
- Check the troubleshooting section above
- Review Hostinger error logs
- Ensure all dependencies match requirements.txt

---

**Live Demo:** [https://sketchey.com](https://sketchey.com) *(if deployed)*

**Repository:** [github.com/your-username/sketchey.com](https://github.com/your-username/sketchey.com)
