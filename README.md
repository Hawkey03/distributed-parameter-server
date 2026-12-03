# distributed-parameter-server
A distributed parameter server for machine learning, exploring asynchronous communication, consistency models, scalability, elasticity, and fault tolerance.

## Setup steps

1. Generate the `grpc` files.
    ```zsh
    python3 -m grpc_tools.protoc \
    --proto_path=proto \
    --python_out=src/parameter_server/generated \
    --grpc_python_out=src/parameter_server/generated \
    --pyi_out=src/parameter_server/generated \
    proto/parameter_server.proto
    ```
