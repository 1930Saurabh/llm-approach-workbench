# ADR 0001: SQLite persistence and shared provider interface

- **Status:** Accepted
- **Decision:** Use SQLite for local sweep/run persistence and a shared provider interface for model adapters.
- **Context:** The workbench is a local-first benchmarking project. It needs repeatable offline tests and the ability to swap providers without changing approach implementations.
- **Consequences:** SQLite keeps setup simple and supports local iteration. Provider adapters normalize response usage and latency. This is not intended as a multi-user production database architecture.
