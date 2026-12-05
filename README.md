# IA Trading Bot

Proyecto en Python para probar estrategias cuantitativas con datos diarios del S&P 500. Incluye un motor de backtesting con comisiones y deslizamiento, herramientas para comparar estrategias contra comprar y mantener SPY, y un seguimiento simulado de señales RSI-2.

El proyecto funciona en simulación y no envía órdenes a un bróker. En la ronda principal de investigación, ninguna de las cinco familias evaluadas superó el criterio predefinido frente a comprar y mantener SPY. Puedes consultar el [protocolo](docs/research/2026-07-11_protocolo_sp500.md) y [los resultados](docs/research/2026-07-11_sp500_resultados.txt).

## Inicio rápido

Necesitas [uv](https://docs.astral.sh/uv/). El proyecto usa Python 3.13 y uv puede instalarlo si hace falta.

```bash
git clone https://github.com/eduresvez8-code/IA-TRADING-BOT.git
cd IA-TRADING-BOT
uv sync --locked
uv run --locked python -m src.main --check
```

Después de instalar las dependencias, ejecuta un backtest con precios ficticios y comprueba que el capital final coincide con el capital inicial más el resultado neto de las operaciones. La prueba funciona sin red y sin credenciales.

```bash
uv run --locked python -m pytest -q tests/backtest/test_engine.py::TestAccounting::test_equity_equals_initial_plus_pnl
```

Para correr todas las pruebas, usa `uv run --locked python -m pytest -q`.

## Explorar el proyecto

- [Configuración](config/settings.yaml). Parámetros de las estrategias, costos y fecha de corte entre entrenamiento y evaluación.
- [Motor de backtesting](backtest/engine.py). Simulación de señales, operaciones y evolución del capital.
- [Datos del S&P 500](src/data/sp500.py). Descarga de precios y composición histórica para los experimentos con datos reales.
- [Seguimiento RSI-2](docs/PAPER_TRADING_RSI2.md). Registro de señales simuladas con precios recientes.

## Contribuciones

Puedes abrir un issue con los pasos para reproducir un problema o proponer un cambio mediante un pull request. Para cambios en el motor o las estrategias, incluye la prueba correspondiente. Para cambios de investigación, explica cómo fijaste el periodo de evaluación antes de examinar sus resultados y cómo comparaste la estrategia con su referencia.

## Licencia

El código del proyecto de trading publicado a partir de este cambio se comparte bajo la [licencia MIT](LICENSE). Los datos de terceros conservan sus propios términos. Esta licencia se aplica al proyecto de trading y excluye el material de otros proyectos que aparezca en commits anteriores.
