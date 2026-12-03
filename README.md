# distributed-parameter-server
A distributed parameter server for machine learning, exploring asynchronous communication, consistency models, scalability, elasticity, and fault tolerance.

## Requirements

- Python 3.12.16
- pip

## Setup steps

1. Add dependencies to python by running the following:
    ```zsh
    pip install -r requirements.txt
    ```

2. Generate the `grpc` files.
    ```zsh
    python3 -m grpc_tools.protoc \
    --proto_path=proto \
    --python_out=src/parameter_server/generated \
    --grpc_python_out=src/parameter_server/generated \
    --pyi_out=src/parameter_server/generated \
    proto/parameter_server.proto
    ```

3. Edit `src/parameter_server/generated/parameter_server_pb2_grpc.py` file to 
properly import the `parameter_server_pb2`.
    
    From:
    ```py
    import parameter_server_pb2 as parameter__server__pb2
    ```
    To:
    ```py
    from . import parameter_server_pb2 as parameter__server__pb2
    ```

## Single-node Unit Tests

### VSCode
Use the following `launch.json` configuration:
```json
[
    {
        "name": "DPS: UnitTests (part a)",
        "type": "debugpy",
        "request": "launch",
        "python": ".../3.12.16/bin/python", # Your python directory
        "module": "unittest",
        "args": [
            "-v",
            "tests/test_part_a.py"
        ],
        "cwd": "${workspaceFolder}",
        "env": {
            "PYTHONPATH": "${workspaceFolder}/src/parameter_server"
        },
        "justMyCode": true
    }
]
```

### 
