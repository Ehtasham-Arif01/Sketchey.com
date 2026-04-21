import sys
import os
from app import app as application

# Ensure the project root is on sys.path for Passenger/WSGI
project_home = os.path.dirname(os.path.abspath(__file__))
if project_home not in sys.path:
    sys.path.insert(0, project_home)
