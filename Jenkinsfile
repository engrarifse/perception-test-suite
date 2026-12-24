pipeline {
    agent { label 'windows' }
    options { timeout(time: 30, unit: 'MINUTES') }
    stages {
        stage('Set up') {
            steps {
                bat 'py -m venv .venv'
                bat '.venv\\Scripts\\python -m pip install -r requirements.txt'
                bat '.venv\\Scripts\\python scripts\\download_data.py'
            }
        }
        stage('Unit tests') {
            steps { bat '.venv\\Scripts\\python -m pytest -m unit --junitxml=reports\\unit.xml' }
        }
        stage('Detector tests') {
            steps { bat '.venv\\Scripts\\python -m pytest -m "not unit" --junitxml=reports\\detector.xml --html=reports\\report.html --self-contained-html' }
        }
    }
    post {
        always {
            junit 'reports/*.xml'
            archiveArtifacts artifacts: 'reports/**', allowEmptyArchive: true
        }
    }
}
