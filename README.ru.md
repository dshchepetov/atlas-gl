# Atlas GL

**Одна карта в шести материалах.**

[![Карта Византии 1025 года в шести видах](docs/looks.jpg)](docs/RELIEF.md)

[Шоурил на минуту](https://github.com/dshchepetov/atlas-gl/releases/latest/download/Atlas-GL-relief-RU.mp4) · [Скачать исходники](https://github.com/dshchepetov/atlas-gl/archive/refs/heads/main.zip) · [English](README.md)

[Посмотрите ролик в браузере](https://shchepetov.com/atlas-gl/) и сравните, как выглядит один и тот же берег Средиземного моря на мозаике, пергаменте и бумажной аппликации.

Atlas GL собирает план с картой для документального фильма из одного файла JSON. Новый рельефный режим вырезает горы и ступенчатое дно по настоящим высотам, покрывает государства лаком или сусальным золотом и ставит названия на карту объёмными буквами. В комплекте шесть сцен. Нужны Python, FFmpeg и Chrome, Edge или Chromium.

```sh
python -m pip install -r requirements.txt -r requirements-relief.txt
python atlas.py relief examples/relief/parchment.json --check
python atlas.py relief examples/relief/parchment.json --draft
```

Команда с `--check` за несколько секунд находит корабль, который идёт по суше, и название, которое вылезает за кадр. При первом запуске для нового района программа скачает карту высот. Материал задаётся полем `look.material`: `model`, `mosaic`, `parchment`, `engraving`, `staff` или `paper`. [Все поля и примеры, на английском](docs/RELIEF.md).

| [Ганнибал, 218 г. до н. э.](examples/relief/model.json) | [Юстиниан, 554 год](examples/relief/mosaic.json) | [Египет, 1798 год](examples/relief/engraving.json) |
| --- | --- | --- |
| ![Путь Ганнибала через Альпы](docs/relief-model.jpg) | ![Завоевания Юстиниана](docs/relief-mosaic.jpg) | ![Французский флот у Александрии](docs/relief-engraving.jpg) |

В обычном режиме карт появились линии фронта, штриховка занятых земель и названия, изогнутые по местности. Посмотреть их можно командой `python atlas.py demo frontline --draft`.

## Персонажи

**Один кот моргает, второй косится на него. Человек разводит руками.**

[![Два кота и человек в вязаной жилетке](docs/cast.png)](docs/Cast.mp4)

[Посмотреть пример](docs/Cast.mp4) · [Персонажи и одежда](atlas_gl/cast/README.md)

К картам, рельефу и городам в Atlas GL добавились две анимированные 3D-модели. У кота 49 костей и 28 движений. У человека 61 кость и 14 движений. В обеих руках отдельно двигаются пальцы. Движение ткани рассчитано заранее. Для экспорта моделей достаточно Python и зависимостей проекта.

```sh
python atlas.py cast --still output/friends.png --time 0.87
python atlas.py cast --movie output/friends.mp4
python atlas.py cast --export output/wardrobe
```

В [duet.json](atlas_gl/cast/duet.json) серый и рыжий коты используют один скелет. Скопируйте профиль, задайте цвет шерсти и глаз, ширину туловища и мордочки, размер ушей. У каждого актёра в кадре свои движения и время начала. Пример шапки показывает, как добавлять слои и крепить их к костям. Для новой свободной одежды нужны выкройка и отдельный расчёт ткани. [Ещё один пример показывает передачу предмета между героями](docs/PERFORMERS.md).

## Карты и рельеф

**Зачем делать крюк в два километра по дороге в город?**

[![Золотая линия пересекает мост и проходит через ворота](docs/crossing.gif)](https://github.com/dshchepetov/atlas-gl/releases/tag/v0.2.1)

[**Скачать движок в ZIP**](https://github.com/dshchepetov/atlas-gl/archive/refs/heads/main.zip) · [Ролик на русском, 30 секунд](https://github.com/dshchepetov/atlas-gl/releases/download/v0.2.1/Atlas-GL-RU.mp4) · [English](README.md)

Atlas GL помогает авторам документальных фильмов объяснить, как местность влияет на ход событий. В ролике дорога по долине длиннее прямой примерно на два километра. Зато её высшая точка почти на 900 метров ниже. На мосту масштаб меняется. Стоит сдвинуть путь на шесть метров, и он упрётся в башню.

Для сравнения двух подходов к Штерцингу движок берёт высоты из цифровой модели рельефа. В городке он проверяет пересечения пути со стенами, прохождение через заданный проём и видимость трёх выбранных точек с камеры. Переход от общего плана к виду с моста позволяет увидеть, как дорога проходит под башней.

Камера, маршрут и время появления надписей задаются в JSON. Команда `demo` запускает восемь готовых сцен. Городок по мотивам Штерцинга в Южном Тироле собирается на компьютере из кода и карты высот. После установки зависимостей все примеры работают без интернета.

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

Сначала появится пробный кадр, затем **`output/diorama.mp4`**. При первом запуске движок создаст в `cache/village/` рельеф, мост, здания и лес. В сцене около 8,91 млн треугольников. Полное качество использует три временные выборки и внутреннее разрешение 3840 × 2160. Итоговый файл имеет размер кадра 1920 × 1080.

## Как поменять маршрут

Скопируйте `examples/overview.json` в `examples/my-route.json`. В первом слое `layers` измените точки `path`. Каждая пара содержит долготу и широту именно в этом порядке. Положение подписей меняется отдельно в `ll`. Сохраните параметры области `origin` и `width_km` для комплектной карты.

```powershell
.\.venv\Scripts\python.exe atlas.py render examples/my-route.json --draft --frame 1 4 6
.\.venv\Scripts\python.exe atlas.py render examples/my-route.json --name my-first-take
```

Для другого дубля укажите новое имя. Для остальных примеров замените `diorama` в команде `demo` на `overview`, `terrain`, `approach`, `gate`, `flyover`, `frontline` или `portrait`. Последний вариант использует отдельную вертикальную камеру 1080 × 1920.

Релиз проверен на Windows x64, Python 3.13 и RTX 4090. Остальные конфигурации пока не проверялись. На macOS штатный OpenGL не поддерживает требуемую версию. В режиме `--draft` качество просчёта снижается, геометрия города остаётся полной.

## Как увидеть, что изменилось на мосту

Первая команда найдёт Штерцинг по итальянскому названию. Вторая соберёт примеры, третья покажет мост утром и вечером.

```powershell
.\.venv\Scripts\python.exe atlas.py find "Vipiteno"
.\.venv\Scripts\python.exe examples/cinema/build.py
.\.venv\Scripts\python.exe atlas.py render cache/cinema/states.json --draft
```

Откройте `output/states-draft.mp4`. На отметке 2,5 секунды на мосту появится стена. В файле `output/states-draft.atlas.json` поле `cinema.rays` покажет, что перекрыло обзор и на каком расстоянии.

Чтобы пройти с карты Альп к воротам, соберите три отдельных плана и посмотрите их по порядку. Уклон и перепад высот ищите в `cinema.terrain` рядом с роликом о перевале. Последняя команда покажет колонну из 18 грузовиков.

```powershell
.\.venv\Scripts\python.exe atlas.py flight cache/cinema/wide.json cache/cinema/terrain.json cache/cinema/street.json --out output/trip
.\.venv\Scripts\python.exe atlas.py render output/trip/wide.json --draft
.\.venv\Scripts\python.exe atlas.py render output/trip/terrain.json --draft
.\.venv\Scripts\python.exe atlas.py render output/trip/street.json --draft
.\.venv\Scripts\python.exe atlas.py render cache/cinema/convoy.json --draft
```

Только для примера с ударом по кладке установите Physika в то же окружение.

```powershell
.\.venv\Scripts\python.exe -m pip install physika==0.2.1
.\.venv\Scripts\python.exe atlas.py render cache/cinema/impact.json --draft
```

При повторной сборке укажите новую папку внутри `output/` для `flight` и новое имя через `--name` для каждого MP4. [Параметры сцен и примеры](docs/CINEMA.md) · [История изменений](CHANGELOG.md).

## Что входит в репозиторий

* [Редактирование сцен и сборка шоурила](docs/SCENES.md) с русскими или английскими титрами. В опубликованных роликах звучит Alpine Pass из Google Flow Music. Для самостоятельной сборки есть синтезируемая мелодия и параметр `--music` для своей записи.
* [Генератор городка](examples/village/town.py), [отрисовка карты](atlas_gl/sequence.py) и [проверки пути](atlas_gl/spatial_gl.py).
* [Условия MIT](LICENSE) для кода и [отдельные условия для материалов](CREDITS.md). При распространении сохраняйте сведения об авторах и лицензиях.

План города и маршруты придуманы для демонстрации. Высоты усилены для наглядности. Каждая из трёх сцен снята своей камерой.
