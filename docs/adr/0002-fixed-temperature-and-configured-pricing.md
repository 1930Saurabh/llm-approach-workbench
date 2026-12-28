# ADR 0002: Fixed comparison parameters and explicit pricing

- **Status:** Accepted
- **Decision:** Keep generation temperature fixed for controlled approach comparisons and load model prices from configuration. Unknown prices remain null.
- **Context:** The primary independent variable is the approach. Varying temperature at the same time would confound comparisons. Invented or stale prices would make cost findings unreliable.
- **Consequences:** Results should record the model and generation parameters. Costs are only calculated when configured prices are available; unknown generation or judge costs must be reported as unknown.
