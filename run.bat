\
        @echo off
        REM Activate virtualenv if exists
        if exist venv\Scripts\activate.bat (
          call venv\Scripts\activate.bat
        )
        python app.py
        pause
