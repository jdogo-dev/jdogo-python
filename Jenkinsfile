// jdogo-python: test, build and (on a release tag, when asked) publish to PyPI.
//
// Jenkins runs in Docker with the host's Docker socket, like the other kernel-gate pipelines: each tool
// runs in its own pinned container against the job's workspace on the host.
//
// Credentials (Jenkins > Credentials):
//   pypi-api-token   Secret text: a PyPI API token scoped to the "jdogo" project
pipeline {
  agent any

  options {
    disableConcurrentBuilds()
    buildDiscarder(logRotator(numToKeepStr: '20'))
    timeout(time: 30, unit: 'MINUTES')
    timestamps()
  }

  parameters {
    booleanParam(name: 'PUBLISH', defaultValue: false, description: 'On a release tag (vX.Y.Z): upload the wheel and sdist to PyPI')
  }

  environment {
    PYTHON_IMAGE   = 'python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016'
    GITLEAKS_IMAGE = 'ghcr.io/gitleaks/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f'
    PIP_CACHE_VOLUME = 'jenkins-shared-pip'
  }

  stages {
    stage('Resolve Workspace Mount') {
      steps {
        script {
          env.JENKINS_HOME_SOURCE = sh(
            script: '''docker inspect "$HOSTNAME" --format '{{range .Mounts}}{{if eq .Destination "/var/jenkins_home"}}{{.Source}}{{end}}{{end}}' ''',
            returnStdout: true
          ).trim()
          if (!env.JENKINS_HOME_SOURCE) {
            error 'Could not resolve the host mount backing /var/jenkins_home in the Jenkins container.'
          }
          env.HOST_WORKSPACE = "${env.JENKINS_HOME_SOURCE}/workspace/${env.JOB_NAME}"
        }
      }
    }

    stage('Fetch Spec Fixtures') {
      steps {
        // The jdogo-dev repositories are private. git gets the token from a one-off credential helper,
        // so it is never part of a URL, the git config or the build log.
        withCredentials([usernamePassword(credentialsId: 'github-jdogo-dev', usernameVariable: 'GH_USER', passwordVariable: 'GH_TOKEN')]) {
          sh '''
            git submodule sync --recursive
            git -c credential.helper= -c 'credential.helper=!f() { echo "username=$GH_USER"; echo "password=$GH_TOKEN"; }; f' submodule update --init --recursive
          '''
        }
      }
    }

    stage('Scan Repository for Secrets') {
      steps {
        sh '''
          docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
            -v "$HOST_WORKSPACE":/repo:ro "$GITLEAKS_IMAGE" \
            dir /repo --config=/repo/.gitleaks.toml --no-banner --no-color --redact
        '''
      }
    }

    stage('Test') {
      steps {
        sh '''
          docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
            -v "$HOST_WORKSPACE":/workspace -v "$PIP_CACHE_VOLUME":/tmp/.cache/pip -w /workspace \
            "$PYTHON_IMAGE" sh -ec '
              python -m venv /tmp/venv
              /tmp/venv/bin/pip install -q -e . tiktoken
              /tmp/venv/bin/python -m unittest discover -s tests
              /tmp/venv/bin/jdogo --version'
        '''
      }
    }

    stage('Build Package') {
      steps {
        sh '''
          docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
            -v "$HOST_WORKSPACE":/workspace -v "$PIP_CACHE_VOLUME":/tmp/.cache/pip -w /workspace \
            "$PYTHON_IMAGE" sh -ec '
              rm -rf dist
              python -m venv /tmp/venv
              /tmp/venv/bin/pip install -q build twine
              /tmp/venv/bin/python -m build
              /tmp/venv/bin/twine check dist/*'
          sha256sum dist/* | tee dist/SHA256SUMS
        '''
        archiveArtifacts artifacts: 'dist/*', fingerprint: true
      }
    }

    stage('Publish to PyPI') {
      when {
        allOf {
          buildingTag()
          expression { params.PUBLISH }
        }
      }
      steps {
        sh '''
          VERSION="${TAG_NAME#v}"
          grep -q "^version = \\"$VERSION\\"" pyproject.toml || { echo "Tag $TAG_NAME does not match the version in pyproject.toml"; exit 1; }
        '''
        withCredentials([string(credentialsId: 'pypi-api-token', variable: 'TWINE_PASSWORD')]) {
          sh '''
            set +x
            docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
              -e TWINE_USERNAME=__token__ -e TWINE_PASSWORD \
              -v "$HOST_WORKSPACE":/workspace -v "$PIP_CACHE_VOLUME":/tmp/.cache/pip -w /workspace \
              "$PYTHON_IMAGE" sh -ec '
                python -m venv /tmp/venv
                /tmp/venv/bin/pip install -q twine
                /tmp/venv/bin/twine upload --non-interactive dist/*.whl dist/*.tar.gz'
          '''
        }
      }
    }
  }

  post {
    success { echo "jdogo-python: ${env.TAG_NAME ?: env.BRANCH_NAME ?: 'build'} passed" }
    failure { echo 'jdogo-python: build failed' }
  }
}
