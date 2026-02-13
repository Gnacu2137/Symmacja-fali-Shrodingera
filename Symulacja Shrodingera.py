import numpy as np
import pygame

# Do zrobienia:
# Dodać tryb wyświetlania, który pokazuje wszystkie wykresy na raz

SIZE = 400  # ilośc komórek

dx = 5e-10
m = 9.109e-31
hbar = 1.0545718e-34
eV = 1.60218e-19

ra = 0.01
dt = (2 * m * dx**2 * ra) / hbar

div = 10

k0 = 2e9
x0 = SIZE // 4
g_width = SIZE // div

E = (hbar**2 * k0**2) / (2 * m)

wavelength = 2 * np.pi / k0

x = np.linspace(0, SIZE-1, SIZE)

cell_size = 3
INTERFACE_WIDTH = 200
WIDTH = cell_size*SIZE
HEIGHT = 1000

WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
RED = (255, 0, 0)
GRAY = (214, 209, 201)
BLACK = (0, 0, 0)
GREEN = (15, 230, 30)
RNG = (120, 30, 190)

pygame.init()
screen = pygame.display.set_mode((WIDTH + INTERFACE_WIDTH, HEIGHT))

V = np.zeros(SIZE)
psi_real = np.exp(-((x-x0)**2)/(4 * g_width**2)) * np.cos(k0*x)
psi_imag = np.exp(-((x-x0)**2)/(4 * g_width**2)) * np.sin(k0*x)

print(f"Energia pakietu: {E / eV:.5f} eV")
print(f"λ: {wavelength*1e9:.2f} nm")


def update_real(psi_r, psi_i, pot):             # Funkcja do odświeżania psi rzeczywistyego
    psi_real_next = np.copy(psi_r)
    for s in range(1, SIZE - 1):
        psi_real_next[s] = psi_r[s] - ra * (psi_i[s+1] - 2*psi_i[s] + psi_i[s-1]) + (dt/hbar) * pot[s] * psi_i[s]
    psi_real_next[0] = 0
    psi_real_next[-1] = 0
    return psi_real_next


def update_imag(psi_i, psi_r, pot):         # Funkcja do odświeżania psi urojonego,
    psi_imag_next = np.copy(psi_i)          # z jakiegoś powodu musza byc odzielne, inaczej nie działa
    for s in range(1, SIZE - 1):
        psi_imag_next[s] = psi_i[s] + ra * (psi_r[s+1] - 2*psi_r[s] + psi_r[s-1]) - (dt/hbar) * pot[s] * psi_r[s]
    psi_imag_next[0] = 0
    psi_imag_next[-1] = 0
    return psi_imag_next


def prob(psi1, psi2):           # obliczanie modułu psi
    p = np.zeros(SIZE)

    for n in range(1, SIZE-1):
        p[n] = psi1[n] ** 2 + psi2[n]**2

    return p


def change_pot(v_rects, pot):
    for (p_x, p_y, s_x, s_y) in v_rects:
        p_x //= cell_size
        s_x //= cell_size
        s_y //= cell_size

        if p_y < HEIGHT//2:                                       # sprawdzamy czy potencjał jest ujemny
            pot_val = (s_y / (HEIGHT // 2)) * eV
        else:
            pot_val = (-s_y / (HEIGHT // 2)) * eV

        pot[p_x:p_x + s_x] = pot_val
        return pot


def rec_delete(boxes, pos):
    for i, box in enumerate(boxes):
        if box.collidepoint(pos):
            boxes[i] = pygame.Rect(box.x, box.y, box.width, 0)  # wysokosc bariery 0 oznacza V=0 w tym miejscu

    return boxes


# jakies funkcjke od chata do liczenia czegos
def calc_reflect_transmit(prob_array, v_start, v_end):
    left = np.sum(prob_array[:v_start])  # Odbicie
    right = np.sum(prob_array[v_end:])  # Przenikanie
    between = np.sum(prob_array[v_start:v_end])  # Wewnątrz bariery
    return right, left, between     # jakies


def calc_packet_spread(prob_array, delx):
    norm = np.sum(prob_array)
    xs = np.arange(SIZE) * delx

    x_mean = np.sum(xs * prob_array) / norm
    x2_mean = np.sum(xs**2 * prob_array) / norm

    sigma2 = x2_mean - x_mean**2
    sigma = np.sqrt(sigma2)
    return sigma


def plot_height(height, fpl_type: str):
    if fpl_type == 'prob':
        return HEIGHT - height
    elif fpl_type == 'waves':
        return (HEIGHT // 2) - height
    else:
        return height


def draw_psis(window, psi_r, psi_i, show_all: bool):
    max_val = abs(np.max(psi_r))
    H = HEIGHT
    if show_all:
        H = HEIGHT // 3             # skalowanie przy wyswielaniu wszystkich
    scale = H * 0.45 / max_val if max_val != 0 else 1

    points_r = []
    points_i = []

    for i in range(SIZE):
        x_pos = i * cell_size
        height = psi_r[i] * scale
        y_pos = plot_height(height, 'waves')        # tutaj nie dodajemy if show_all, bo juz jest na srodku
        points_r.append((x_pos, y_pos))             # tylko skalujemy

    max_val = abs(np.max(psi_i))

    if show_all:
        H = HEIGHT // 3
    scale = H * 0.45 / max_val if max_val != 0 else 1

    for i in range(SIZE):
        x_pos = i * cell_size
        height = psi_i[i] * scale
        y_pos = plot_height(height, 'waves')        # tak samo tu, logiczne
        points_i.append((x_pos, y_pos))

    pygame.draw.lines(window, BLUE, False, points_r, 2)
    pygame.draw.lines(window, RED, False, points_i, 2)


def draw_probability(window, prob_array, show_all: bool):
    max_val = np.max(prob_array)
    H = HEIGHT
    if show_all:
        H = HEIGHT // 3     # skalowanie przy wyswielaniu wszystkich
    scale = H * 0.9 / max_val if max_val != 0 else 1

    points_p = []
    for i in range(SIZE):
        x_pos = i * cell_size
        height = prob_array[i] * scale
        y_pos = plot_height(height, 'prob')
        if show_all:
            y_pos -= H * 2      # skalowanie przy wyswielaniu wszystkich
        points_p.append((x_pos, y_pos))

    pygame.draw.lines(window, BLUE, False, points_p, 2)


def draw_barrier(window, v_rects, show_all: bool):        # rysowanie bariery potencjału

    for rec in v_rects:
        if show_all:    # tu jest syf ze skalowaniem tego jak mają się wszystkie wyswietlac. Nie pytaj jak dziala,
            if rec.y + ((HEIGHT*5) // 12) <= ((HEIGHT*5) // 6):                            # bo działa XD
                pygame.draw.rect(window, RED, (rec.x, ((HEIGHT * 5) // 6) - rec.height//3, rec.width, rec.height//3), 5)
            else:
                pygame.draw.rect(window, RED, (rec.x, ((HEIGHT * 5) // 6), rec.width, rec.height//3), 5)
        else:
            pygame.draw.rect(window, RED, rec, 5)


def draw_background_net(win, sizex, sizey):             # rysowanie siatki
    nx = sizex // 100
    ny = sizey // 100

    for strp in range(1, nx):
        pygame.draw.line(win, BLACK, (int(sizex*(strp/nx)), 0), (int(sizex*(strp/nx)), sizey), 1)

    for strp in range(1, ny):
        pygame.draw.line(win, BLACK, (0, int(sizex*(strp/ny))), (sizex, int(sizex*(strp/ny))), 1)


def if_clicked(x_s, y_s, sx, sy, mouse):
    return x_s < mouse[0] < x_s + sx and y_s < mouse[1] < y_s + sy


running = True

var = 0

plot_type = 'prob'
pb_cl = RED

Vb_cl = RED

stop_sim = False
show3types = False

clock = pygame.time.Clock()

rects = []
rects_s = []
rects_e = []

line1 = ((0, HEIGHT//2), (WIDTH, HEIGHT//2))
pot_line = pygame.draw.line(screen, RED, line1[0], line1[1], 5)

while running:
    screen.fill(WHITE)
    mouse_pos = (0, 0)  # resetujemy pozycję myszy abuy nie była w żadnym przycisku

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            mouse_pos = pygame.mouse.get_pos()
            if event.button == 1:
                mouse_pos_start = pygame.mouse.get_pos()
            elif event.button == 3:
                if plot_type == 'V':        # Aby usuwanie bariery działało tylko na wykresie potencjału
                    rects = rec_delete(rects, mouse_pos)
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                mouse_pos_end = pygame.mouse.get_pos()

                x_diff = mouse_pos_end[0] - mouse_pos_start[0]
                y_diff = mouse_pos_end[1] - mouse_pos_start[1]

                if pot_line.collidepoint(mouse_pos_start) and plot_type == 'V':  # Sprawdzam czy myszka jestna czerwonej
                    if x_diff < 0 < y_diff:                                     # lini i dodajemy bariere potenacjału
                        rect1 = pygame.Rect(mouse_pos_start[0]+x_diff, mouse_pos_start[1], -x_diff, y_diff)

                    elif y_diff < 0 < x_diff:
                        rect1 = pygame.Rect(mouse_pos_start[0], mouse_pos_start[1] + y_diff, x_diff, -y_diff)

                    elif y_diff < 0 and x_diff < 0:
                        rect1 = pygame.Rect(mouse_pos_start[0] + x_diff, mouse_pos_start[1] + y_diff, -x_diff, -y_diff)

                    else:
                        rect1 = pygame.Rect(mouse_pos_start[0], mouse_pos_start[1], x_diff, y_diff)

                    if not any(r.colliderect(rect1) for r in rects):
                        rects.append(rect1)

    if not stop_sim:
        for _ in range(10):
            psi_imag = update_imag(psi_imag, psi_real, V)       # uaktualniamy funkcję falową
            psi_real = update_real(psi_real, psi_imag, V)
            probability = prob(psi_real, psi_imag)
            sigma = calc_packet_spread(probability, dx)

    if plot_type == 'prob':                 # rysujemy prawdopodobieńtwo jeśli taki jest type wykresu
        draw_probability(screen, probability, show3types)

    elif plot_type == 'waves':
        draw_psis(screen, psi_real, psi_imag, show3types)

    elif plot_type == 'V':
        line1 = ((0, HEIGHT // 2), (WIDTH, HEIGHT // 2))
        pot_line = pygame.draw.line(screen, RED, line1[0], line1[1], 5)
        if rects:
            V = change_pot(rects, V)
            draw_barrier(screen, rects, show3types)

    elif plot_type == 'all':
        draw_probability(screen, probability, show3types)
        draw_psis(screen, psi_real, psi_imag, show3types)

        line1 = ((0, (HEIGHT*5) // 6), (WIDTH, (HEIGHT*5) // 6))
        pot_line = pygame.draw.line(screen, RED, line1[0], line1[1], 5)
        if rects:
            draw_barrier(screen, rects, show3types)

    draw_background_net(screen, WIDTH, HEIGHT)

    pygame.draw.rect(screen, GRAY, (WIDTH, 0, INTERFACE_WIDTH, HEIGHT))

    # Sprawdzamy czy przycisk został kliknięty i zmieniamy tryb wykresu plot_type
    ptb_start = [WIDTH + int(INTERFACE_WIDTH*0.65), int(HEIGHT*0.05)]
    ptb_size = [int(HEIGHT*0.05), int(HEIGHT*0.05)]
    plot_type_button = pygame.draw.rect(screen, pb_cl, (ptb_start, ptb_size))
    pt_button_clicked = if_clicked(ptb_start[0], ptb_start[1], ptb_size[0], ptb_size[1], mouse_pos)

    # Sprawdzamy czy przycisk został kliknięty i zmieniamy tryb symulacji
    # nazwy z V, bo wcześniej to był guzik od potecjału, teraz zatrzymuje symulacje, nie chce mi się zmieniać nazw teraz
    Vb_start = [WIDTH + int(INTERFACE_WIDTH*0.65), int(HEIGHT*0.15)]
    Vb_size = [int(HEIGHT*0.05), int(HEIGHT*0.05)]
    V_button = pygame.draw.rect(screen, Vb_cl, (Vb_start, Vb_size))
    V_button_clicked = if_clicked(Vb_start[0], Vb_start[1], Vb_size[0], Vb_size[1], mouse_pos)

    if pt_button_clicked:
        if plot_type == 'prob':
            pb_cl = BLUE
            plot_type = 'waves'

        elif plot_type == 'waves':
            pb_cl = GREEN
            plot_type = 'V'

        elif plot_type == 'V':
            pb_cl = RNG
            plot_type = 'all'
            show3types = True
        elif plot_type == 'all':
            pb_cl = RED
            plot_type = 'prob'
            show3types = False

    elif V_button_clicked:
        if stop_sim:
            Vb_cl = RED
            stop_sim = not stop_sim
        else:
            Vb_cl = BLUE
            stop_sim = not stop_sim

    font = pygame.font.SysFont(None, 21)
    sigma_nm = sigma * 1e9   # konwersja na nanometry
    text_surf = font.render(f"Szerokość pakietu: {sigma_nm:.2f} nm", True, BLACK)
    screen.blit(text_surf, (WIDTH, HEIGHT - 30))

    pygame.display.flip()

    clock.tick(60)
