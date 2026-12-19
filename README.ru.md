# Atlas GL

**От карты Альп до поворота за городскими воротами.**

[![Золотая линия пересекает мост и проходит через ворота](docs/crossing.gif)](https://github.com/dshchepetov/atlas-gl/releases/latest)

[**Скачать движок в ZIP**](https://github.com/dshchepetov/atlas-gl/releases/latest/download/atlas-gl.zip) · [Ролик на русском, 30 секунд](https://github.com/dshchepetov/atlas-gl/releases/latest/download/Atlas-GL-RU.mp4) · [English](README.md)

Atlas GL рисует анимированные маршруты на видеокарте. Камера, путь и время появления надписей задаются в JSON. В комплекте пять готовых сцен. Городок по мотивам Штерцинга в Южном Тироле собирается на компьютере из кода и карты высот. После установки зависимостей все примеры работают без интернета.

| [Overview](examples/overview.json) | [Terrain](examples/terrain.json) | [Diorama](examples/diorama.json) |
| --- | --- | --- |
| ![Карта](docs/overview.jpg) | ![Перевал](docs/terrain.jpg) | ![Ворота](docs/diorama.jpg) |
| Общая карта показывает, где начинается и заканчивается путь. | Камера опускается к склону, чтобы показать подъём к перевалу. | На крупном плане маршрут идёт по мосту, скрывается под воротами и поворачивает у церкви. |

## Как получить ролик с городом

Нужны 64-разрядный Python 3.11 или новее, графический драйвер с OpenGL 4.5 и открытая графическая сессия. Для MP4 установите FFmpeg с libx264 и добавьте его в PATH. Кадры PNG можно получать без FFmpeg. Внешние ключи, Blender и Unreal Engine для демо не нужны.

Распакуйте ZIP и откройте PowerShell в папке с `atlas.py`. Команды для Python 3.13 под Windows приведены ниже.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe atlas.py doctor
.\.venv\Scripts\python.exe atlas.py demo diorama --draft --frame 7.8
.\.venv\Scripts\python.exe atlas.py demo diorama
```

Сначала появится пробный кадр, затем **`output/diorama.mp4`**. При первом запуске движок создаст в `cache/village/` рельеф, мост, здания и лес. В сцене около 8,85 млн треугольников. Полное качество использует три временные выборки и внутреннее разрешение 3840 × 2160. Итоговый файл имеет размер кадра 1920 × 1080.

## Как поменять маршрут

Скопируйте `examples/overview.json` в `examples/my-route.json`. В первом слое `layers` измените точки `path`. Каждая пара содержит долготу и широту именно в этом порядке. Положение подписей меняется отдельно в `ll`. Сохраните параметры области `origin` и `width_km` для комплектной карты.

```powershell
.\.venv\Scripts\python.exe atlas.py render examples/my-route.json --draft --frame 1 4 6
.\.venv\Scripts\python.exe atlas.py render examples/my-route.json --name my-first-take
```

Для другого дубля укажите новое имя. Для остальных примеров замените `diorama` в команде `demo` на `overview`, `terrain`, `flyover` или `portrait`. Последний вариант использует отдельную вертикальную камеру 1080 × 1920.

Релиз проверен на Windows x64, Python 3.13 и RTX 4090. Остальные конфигурации пока не проверялись. На macOS штатный OpenGL не поддерживает требуемую версию. В режиме `--draft` качество просчёта снижается, геометрия города остаётся полной.

## Что входит в репозиторий

* [Редактирование сцен и сборка шоурила](docs/SCENES.md) с русскими или английскими титрами и музыкой.
* [Генератор городка](examples/village/town.py), [отрисовка карты](atlas_gl/sequence.py) и [проверки пути](atlas_gl/spatial_gl.py).
* [Условия MIT](LICENSE) для кода и [отдельные условия для материалов](CREDITS.md). При распространении сохраняйте сведения об авторах и лицензиях.

План города и маршруты придуманы для демонстрации. Высоты усилены для наглядности. Каждая из трёх сцен снята своей камерой.
