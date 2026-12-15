import cv2
import numpy as np
import argparse
import os

def redresser_image(input_path, output_path):
    try:
        
        img = cv2.imread(input_path)
        if img is None:
            print(f"Erreur : Impossible de charger l'image.")
            return

        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        
        _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY_INV)

        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print("Aucun contour détecté.")
            return
        
        c = max(contours, key=cv2.contourArea)

        
        rect = cv2.minAreaRect(c)
        (centre), (w, h), angle = rect

        
        if w < h:
            angle = angle - 90
            
        print(f"Angle de rotation calculé : {angle:.2f}°")

        
        (H, W) = img.shape[:2]
        M = cv2.getRotationMatrix2D(centre, angle, 1.0)
        
        
        img_redressee = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        
        dossier_parent = os.path.dirname(output_path)
        if dossier_parent and not os.path.exists(dossier_parent):
            os.makedirs(dossier_parent)

        cv2.imwrite(output_path, img_redressee)
        print(f"Succès ! Image sauvegardée sous : {output_path}")

    except Exception as e:
        print(f"Une erreur est survenue : {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redressement automatique de carte d'identité")
    parser.add_argument("input", help="Chemin de l'image d'entrée")
    parser.add_argument("--output", required=True, help="Chemin de sortie")

    args = parser.parse_args()
    redresser_image(args.input, args.output)

